"""Lazily build a byte-verified native evaluation model for a requested scene."""
from functools import lru_cache
import fcntl
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
from scripts.multimodal.mm03_plant import prepare_pair,signature
from scripts.multimodal.mm03_launch import read,write


@lru_cache(maxsize=1)
def source_identity():
    repo=Path(__file__).resolve().parents[2]
    xml=repo/"sim/scenes/assembly_preview.xml"
    model=ET.parse(xml).getroot()
    files=[xml,repo/"config/door.yaml",*[repo/"scripts"/n for n in
           ("p6_scene.py","build_assembly.py","build_doors.py","p4_fixed_door.py")]]
    for item in model.iter():
        if item.get("file") is not None:
            if item.tag!="mesh":return None
            files.append((xml.parent/model.find("compiler").get("meshdir","")/item.get("file")).resolve())
    keys=[]
    for path in sorted(set(files)):
        with path.open("rb") as stream:
            keys.append((str(path),hashlib.file_digest(stream,"sha256").hexdigest()))
    return signature([mj.__version__,keys])


def evaluation_file(root,scene,side,goal,cfg):
    # Call only after the ordinary case/freeze checks. Never enumerate held scenarios.
    if mj.__version__!="3.3.0" or goal not in (15,25): return None
    identity=source_identity()
    if identity is None:return None
    folder=Path(root)/"resources/evaluation_models"
    folder.mkdir(parents=True,exist_ok=True)
    key=signature([identity,scene,side])
    # cfg includes the goal, so the requested model is always checked against
    # its own registered scoring/geometry configuration.
    index=folder/(key+".json")
    with (folder/(key+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        entries=read(index)
        if not entries:
            entries=prepare_pair((folder,scene,side))
            write(index,entries)
        record=entries[f"{scene['id']}/{side}/{int(goal)}"]
        if record["config_signature"]!=signature(cfg):return None
    binary=folder/record["file"]
    if record["config_signature"]!=signature(cfg) or binary.stat().st_size!=record["bytes"]:
        raise ValueError(f"Invalid compiled evaluation model: {binary}")
    return binary
