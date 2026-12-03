"""Decode the new MM07 envelope or an original OBS writer-chain snapshot."""
import pickle
from pathlib import Path
from scripts.mm07.common import ABI
from scripts.multimodal.mm05_native import read_snapshot as old_read
from scripts.multimodal.mm05_snapshot_codec import decompress

def read_state(path):
    p=Path(path)
    if p.name=="settled.pkl.zst":return old_read(p)
    value=pickle.loads(decompress(p.read_bytes()))
    if value.get("snapshot_abi")!=ABI or "arrays" not in value["native"]:
        raise ValueError(f"Unrecognized stage snapshot {p}")
    return value
