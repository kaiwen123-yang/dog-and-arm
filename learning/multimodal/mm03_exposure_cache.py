"""Read-only cache of deterministic physical camera features for a frozen source set."""
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import struct
import zlib

import numpy as np
import torch

from .world_model import GRID, VISION_DIM, camera_features


def feature_abi(device):
    device = torch.device(device)
    hardware = (torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device)) if device.type=="cuda" else ("cpu",)
    inputs = (torch.__version__, torch.version.cuda, hardware, str(torch.get_default_dtype()),
              torch.are_deterministic_algorithms_enabled(), GRID, VISION_DIM, 128,
              inspect.getsource(camera_features), inspect.getsource(encode_episode))
    return hashlib.sha256(repr(inputs).encode()).hexdigest()


def image_source_stamp(directory):
    h = hashlib.sha256()
    for name in ("rgb", "depth", "depth_valid", "image_t"):
        st = (directory/(name+".npy")).stat()
        h.update(struct.pack("<5Q",st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns))
    return h.hexdigest()


def encode_episode(directory, device):
    arrays = [np.load(directory/(name+".npy"),allow_pickle=False,mmap_mode="r")
              for name in ("rgb","depth","depth_valid")]
    chunks = [torch.zeros(1,VISION_DIM,device=device)]
    for start in range(0,len(arrays[0]),128):
        inputs = [torch.tensor(np.asarray(a[start:start+128]),device=device) for a in arrays]
        chunks.append(camera_features(*inputs))
    return torch.cat(chunks)


class FrozenExposures:
    def __init__(self, directory, manifest_sha256, device):
        self.device = torch.device(device)
        raw = (directory/"index.json").read_bytes()
        if hashlib.sha256(raw).hexdigest()!=manifest_sha256:
            raise ValueError("Camera cache index checksum changed")
        doc = json.loads(raw)
        if doc["schema"]!="mm03-camera-features-v1" or doc["abi"]!=feature_abi(device):
            raise ValueError("Camera feature code, device or numerical settings changed")
        path = directory/"features.bin"
        if path.stat().st_size!=doc["file_bytes"]:
            raise ValueError("Camera cache payload length changed")
        self.entries = doc["entries"]
        if not isinstance(self.entries,dict):
            raise ValueError("Invalid camera cache source index")
        self.stream = path.open("rb")
        self.hits = self.misses = self.invalid = self.bytes_read = 0

    def close(self):
        self.stream.close()

    def lookup(self, directory, frames):
        entry = self.entries.get(str(directory))
        if entry is None or entry.get("frames")!=frames or image_source_stamp(directory)!=entry.get("source"):
            self.misses += 1
            return None
        try:
            dtype = np.dtype(entry["dtype"])
            if dtype not in (np.float32,np.float64):
                raise ValueError("Unexpected cached camera dtype")
            size = (frames+1)*VISION_DIM*dtype.itemsize
            length = entry["length"]
            if not 0<length<=2*size+64:
                raise ValueError("Invalid camera cache member length")
            self.stream.seek(entry["offset"])
            packed = self.stream.read(length)
            decoder = zlib.decompressobj()
            raw = decoder.decompress(packed,size+1)
            if len(raw)!=size or not decoder.eof or decoder.unused_data or hashlib.sha256(raw).hexdigest()!=entry["sha256"]:
                raise ValueError("Camera cache member checksum changed")
            array = np.frombuffer(raw,dtype=dtype).reshape(frames+1,VISION_DIM)
            tensor = torch.tensor(array,device=self.device)
        except (OSError,TypeError,ValueError,KeyError,zlib.error):
            self.invalid += 1
            self.misses += 1
            return None
        self.hits += 1
        self.bytes_read += len(packed)
        return tensor


@contextmanager
def configured_exposures(root, round_id, seed, device, enabled):
    """A missing, incompatible or damaged optional pack falls back to the source arrays."""
    reader = None
    note = {}
    policy_file = Path(root)/"resources/frozen_wm_exposures.json"
    if enabled and policy_file.is_file():
        try:
            policy = json.loads(policy_file.read_bytes())
            if policy.get("enabled") and policy["from_round"]<=round_id<=policy.get("through_round",round_id):
                reference = (round_id,seed)==(policy.get("reference_round"),policy.get("reference_seed"))
                note.update(reference=reference,comparison_round=round_id==policy.get("reference_round"))
                if not reference:
                    reader = FrozenExposures(Path(policy["directory"]),policy["manifest_sha256"],device)
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as err:
            note["source_fallback"] = str(err)
    try:
        yield reader,note
    finally:
        if reader is not None:
            note.update(hits=reader.hits,misses=reader.misses,invalid=reader.invalid,packed_bytes_read=reader.bytes_read)
            reader.close()


def tensor_digest(tensor):
    """Bound validation transfers while hashing a complete exposure table or decision index."""
    digest = hashlib.sha256(repr((str(tensor.dtype),tuple(tensor.shape))).encode())
    for start in range(0,len(tensor),32768):
        block = tensor[start:start+32768].detach().contiguous().cpu().numpy()
        digest.update(memoryview(block).cast("B"))
    return digest.hexdigest()
