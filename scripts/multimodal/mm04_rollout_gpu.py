"""Width-one, FP32 CUDA graph for a D training lane. Weights remain live across updates."""
import numpy as np
import torch

from scripts.multimodal.mm04_c import encode_input
from scripts.multimodal.mm04_de_learning import SCALE


class RolloutGraph:
    def __init__(self, base, actor):
        self.base = base
        self.actor = actor
        self.encoder = base.belief.enc if base.belief else base.old
        self.device = base.device
        self.scale = torch.tensor(SCALE, device=self.device)
        self.host = torch.zeros(762, pin_memory=True)
        self.view = self.host.numpy()
        self.buffer = self.host.to(self.device)
        self.hist = self.buffer[:520].view(1, 10, 52)
        self.past = self.buffer[520:750].view(1, 10, 23)
        self.sensor = self.buffer[750:753].view(1, 3)
        self.noise = self.buffer[753:].view(1, 9)
        self.visual = torch.zeros(1, 48, device=self.device)
        self.text = torch.zeros(1, 32, device=self.device)
        self.hidden = torch.zeros(1, 1, 96, device=self.device)
        self.graph = None

    @torch.no_grad()
    def reset(self, instruction):
        vocab = self.base.belief.vocab if self.base.belief else self.base.vocab
        self.text.copy_(self.encoder.encode_text(torch.tensor([vocab.encode(instruction)], device=self.device)))
        self.hidden.zero_()
        self.visual.zero_()
        self.stamp = None
        self.first = True

    def _forward(self):
        h, a, network = self.hist, self.past, self.encoder
        if self.base.belief:
            observation = encode_input(network, self.visual, self.text, h[:,-1], a[:,-1],
                                       self.sensor[:,0:1], self.sensor[:,1:2])
            high, feature, _, _, hidden = self.base.belief.model.sequence(observation[:,None], self.hidden)
            state = feature[:,0]
            center = high[:,0] / self.scale
            self.hidden.copy_(hidden)
        else:
            high, _ = network.high_features(self.visual, self.text, h, a, self.sensor)
            center = high / self.scale
            normalized = torch.cat((((h-network.proprio_mean)/network.proprio_std).clamp(-10,10),
                                    ((a-network.action_mean)/network.action_std).clamp(-10,10)), -1)
            state = torch.cat((self.visual, self.text, network.history_model(normalized.flatten(1)),
                               normalized[:,-1], center), 1)
        action = self.actor.compose(state, center, self.noise)
        physical = action * self.scale
        raw = torch.cat((self.base.low(h, a, physical[:,:2]), physical[:,2:]), 1).clamp(-1,1)
        return torch.cat((state, center, action, raw), 1)

    def _capture(self):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            self.output = self._forward()
        self.hidden.zero_()

    @torch.no_grad()
    def step(self, obs, noise):
        h = self.view[:520].reshape(10,52)
        a = self.view[520:750].reshape(10,23)
        if self.first:
            h[:] = obs["p"]
            a[:] = obs["prev"]
        else:
            h[:-1] = h[1:]
            a[:-1] = a[1:]
            h[-1] = obs["p"]
            a[-1] = obs["prev"]
        self.first = False
        if obs["image"] is not None:
            if obs["image_t"] > obs["time"] + 1e-7:
                raise ValueError("Future camera exposure")
            tensors = [torch.as_tensor(np.array(v,copy=True),device=self.device)[None] for v in obs["image"]]
            self.visual.copy_(self.encoder.encode_visual(*tensors))
            self.stamp = obs["image_t"]
        self.view[750:753] = (obs["time"]-self.stamp if self.stamp is not None else 0.,
                              float(self.stamp is not None),obs["time"])
        self.view[753:] = noise
        self.buffer.copy_(self.host,non_blocking=True)
        if self.graph is None:
            self._capture()
        self.graph.replay()
        flat = self.output[0].cpu().numpy()
        n = self.base.dim
        return flat[:n],flat[n:n+9],flat[n+9:n+18],flat[n+18:]
