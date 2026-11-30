"""Assemble the MM03 bridge's camera pairs in their original exposure and batch order."""
from pathlib import Path

import numpy as np
import torch

from learning.multimodal.world_model import camera_features
from scripts.multimodal.mm02_dynamics import metadata


def exposure_segments(members):
    segments = []
    total = 0
    for member in members:
        path = Path(member)
        record = metadata(path)
        clocks = np.load(path / "image_t.npy", mmap_mode="r", allow_pickle=False)
        first = 0
        if record.get("anchor_tick") is not None and record.get("parent_episode") is not None:
            start = float(np.load(path / "t.npy", mmap_mode="r", allow_pickle=False)[0])
            first = int(np.searchsorted(clocks, start + 1e-7, side="right"))
        if first < len(clocks):
            segments.append((path, first, len(clocks)))
            total += len(clocks) - first
    if total == 0:
        raise ValueError("No actual camera exposures in the selected members")
    return segments, total


class FrozenVisualForward:
    """Capture only a full original 128-frame forward with this specific frozen actor."""

    def __init__(self, actor, graph_enabled):
        self.actor = actor
        self.graph_enabled = graph_enabled
        self.graph = None
        self.layout = None
        self.replays = 0
        self.checked = False

    def eager(self, inputs):
        return camera_features(*inputs), self.actor.encode_visual(*inputs)

    def __call__(self, inputs):
        if not self.graph_enabled or len(inputs[0]) != 128:
            return self.eager(inputs)
        layout = tuple((t.shape, t.dtype, t.stride(), t.device) for t in inputs)
        if self.graph is None:
            self.layout = layout
            self.static = [t.clone() for t in inputs]
            side = torch.cuda.Stream(device=inputs[0].device)
            side.wait_stream(torch.cuda.current_stream(inputs[0].device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.eager(self.static)
            torch.cuda.current_stream(inputs[0].device).wait_stream(side)
            try:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=side):
                    self.output = self.eager(self.static)
            except RuntimeError:
                self.graph_enabled = False
                self.graph = None
                return self.eager(inputs)
        if self.layout != layout:
            return self.eager(inputs)
        for dst, src in zip(self.static, inputs):
            dst.copy_(src)
        self.graph.replay()
        if not self.checked:
            reference = self.eager(inputs)
            if not all(torch.equal(a, b) for a, b in zip(self.output, reference)):
                self.graph_enabled = False
                return reference
            self.checked = True
        self.replays += 1
        return self.output


@torch.no_grad()
def bridge_exposures(actor, members, device, *, graph_enabled=True):
    device = torch.device(device)
    segments, total = exposure_segments(members)
    forward = FrozenVisualForward(actor, graph_enabled and device.type == "cuda")
    x = y = None
    pos = 0
    for path, first, end in segments:
        cameras = [np.load(path/(name+".npy"), mmap_mode="c", allow_pickle=False)
                   for name in ("rgb", "depth", "depth_valid")]
        # Bound the upload while preserving the reference's 128-frame forward boundaries.
        for lo in range(first, end, 1024):
            hi = min(end, lo + 1024)
            batch = [torch.as_tensor(np.asarray(a[lo:hi])).to(device, non_blocking=True) for a in cameras]
            for start in range(0, hi-lo, 128):
                inputs = [t[start:start+128] for t in batch]
                phys, visual = forward(inputs)
                if x is None:
                    x = phys.new_empty((total, *phys.shape[1:]))
                    y = visual.new_empty((total, *visual.shape[1:]))
                if phys.dtype != x.dtype:
                    x = x.to(torch.promote_types(x.dtype, phys.dtype))
                if visual.dtype != y.dtype:
                    y = y.to(torch.promote_types(y.dtype, visual.dtype))
                finish = pos + len(phys)
                x[pos:finish].copy_(phys)
                y[pos:finish].copy_(visual)
                pos = finish
    if pos != total:
        raise ValueError("Bridge exposure count changed while reading frozen inputs")
    return x, y, forward.replays

