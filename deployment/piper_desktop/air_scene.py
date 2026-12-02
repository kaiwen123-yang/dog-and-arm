"""Build the tabletop air-demo scene from the verified fixed Piper with its wrist camera."""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj


def build(source, destination):
    xml = ET.parse(source)
    world = xml.find("worldbody")
    for part in list(world):
        if part.get("name", "").startswith("door_single_"):
            world.remove(part)
    xml.getroot().set("model", "PiperH low-speed air demo")
    base = world.find("body[@name='piper_base_link']")
    base.set("pos", "0 0 0.70")
    base.set("quat", "1 0 0 0")
    table = world.find("geom[@name='desk_top']")
    # A broad top at the arm mounting plane covers the nominal swept workspace.
    table.set("pos", "0 0 0.675")
    table.set("quat", "1 0 0 0")
    table.set("size", "0.86 0.86 0.025")
    table.set("rgba", "0.61 0.66 0.67 1")
    for obj in xml.findall(".//asset/mesh"):
        asset = Path(os.path.abspath(source.parent / obj.get("file")))
        if not asset.is_file():
            raise FileNotFoundError(asset)
        obj.set("file", Path(os.path.relpath(asset, destination.parent)).as_posix())
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    ET.indent(xml, space="  ")
    destination.write_text(ET.tostring(xml.getroot(), encoding="unicode")+"\n",encoding="utf8")
    m = mj.MjModel.from_xml_path(str(destination))
    if (m.nq, m.nv, m.nu, m.neq)!=(8,8,7,1):
        raise ValueError("Expected only six arm joints and two coupled fingers")
    print(json.dumps(dict(scene=str(destination), nq=m.nq, nu=m.nu, table_top_in_base_m=0,
                          table_full_size_m=[1.72,1.72,.05], wrist_camera_shell=True)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    build(args.source,args.destination)
