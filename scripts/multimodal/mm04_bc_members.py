"""Seal the ordered MM04 corrective observations once the first twelve episodes settle."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.multimodal.mm03_b import freeze_file
from scripts.multimodal.mm04_de_common import common_parent

# These are exactly the arrays used by frames(), current_bc() and their row mask.
INPUTS = ("t", "image_index", "image_t", "rgb", "depth", "depth_valid", "proprio",
          "previous_action", "execution_source", "expert_request", "expert_action_target",
          "expert_label_valid", "substeps")
SEAL = "common-bc-first12.json"


def read(p):
    return json.loads(p.read_bytes())


def checksum(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_weights(identity):
    for key in ("parent", "low"):
        if identity.get(key) and checksum(identity[key]) != identity[key + "_sha256"]:
            raise ValueError(f"Frozen {key} weights changed: {identity[key]}")


def legacy_members(parent):
    return [p.parent for p in sorted((parent/"episodes").glob("ep*/episode/metadata.json"))[:12]]


def mask(ep):
    arr=lambda name:np.load(ep/(name+".npy"),mmap_mode="r",allow_pickle=False)
    return arr("expert_label_valid") & (arr("substeps")==10) & (arr("execution_source")==0)


def selected_rows(ep):
    return np.flatnonzero(mask(ep)).astype("<i8", copy=False)


def complete_short_parent(parent):
    if (parent/SEAL).is_file():return False
    path=parent/"actual.json"
    if not path.is_file():return False
    state=read(path)
    return state.get("state")=="completed" and len(legacy_members(parent))<12


def episode_members(parent):
    state=read(parent/"actual.json")
    if int(state["episodes"])<12:
        raise ValueError(f"First twelve episodes are not settled: {parent}")
    rows=legacy_members(parent)
    expected=[f"ep{i:06d}" for i in range(12)]
    is_r59=parent.parent.parent.name=="r59"
    if is_r59 and (parent/"reconciled-first-attempt.json").is_file():
        # The failed original ep000000 did not publish a training episode.
        if (parent/"episodes/ep000000/episode/metadata.json").exists():
            raise ValueError("Conflicting original and recovered r59 index zero")
        expected[0]="ep000000-attempt02"
    if [ep.parent.name for ep in rows]!=expected:
        raise ValueError(f"Legacy first twelve do not match the settled index sequence: {parent}")
    return rows


def same_case_result(embedded, result, directory):
    if embedded==result:return True
    # The native writer commits the episode, then appends the judge timing
    # report to the outer case receipt. All preexisting fields must match.
    if set(result)-set(embedded)!={"judge_profile"} or set(embedded)-set(result):return False
    if any(result[k]!=v for k,v in embedded.items()):return False
    profile=result["judge_profile"]
    return (isinstance(profile,dict) and profile.get("path")==str(directory)
            and profile.get("steps")==result["physics_steps"]
            and profile.get("events")==len(result["events"])
            and profile.get("additional_physics_steps")==0)


def record(parent):
    rows=episode_members(parent)
    config=parent/"configuration.json"
    conf=read(config)
    verify_weights(conf["identity"])
    members=[]
    for i,ep in enumerate(rows):
        directory=ep.parent
        reservation=read(directory/"reservation.json")
        result=read(directory/"result.json")
        meta=read(ep/"metadata.json")
        if (Path(reservation["path"])!=directory or reservation["evaluation"] or result["evaluation"]
            or reservation["method"]!=conf["variant"] or meta["split"]!="train"
            or meta["source_policy"]!=conf["variant"] or meta["episode_id"]!=directory.name
            or not same_case_result(meta["case_result"],result,directory)
            or meta["transitions"]!=result["control_intervals"]):
            raise ValueError(f"Unmatched training episode identity: {ep}")
        # replay.npz is committed after the native result and before checkpoint episode count advances.
        files={n:checksum(ep/(n+".npy")) for n in INPUTS}
        for label,path in (("metadata.json",ep/"metadata.json"),("reservation.json",directory/"reservation.json"),
                           ("result.json",directory/"result.json"),("replay.npz",directory/"replay.npz")):
            files[label]=checksum(path)
        idx=selected_rows(ep)
        members.append(dict(index=i,episode=str(ep),files=files,rows=len(idx),
                            row_indices_sha256=hashlib.sha256(idx.tobytes()).hexdigest()))
    return dict(schema="mm04-common-corrective-members-v1",source=str(parent),source_variant=conf["variant"],
                source_configuration_sha256=checksum(config),source_weights=conf["identity"],
                ordered_members=members)


def seal(parent):
    lock=parent/".common-bc-first12.lock"
    with lock.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        obj=record(parent)
        freeze_file(parent/SEAL,obj)
        return obj


def common_data_dependency(root,seed,block):
    parent=common_parent(root,seed,block)
    # Preserve the historical behavior for genuinely finished short blocks.
    return parent/"actual.json" if complete_short_parent(parent) else parent/SEAL


def verified_members(root,seed,block,identity):
    parent=common_parent(root,seed,block)
    verify_weights(identity)
    if complete_short_parent(parent):
        rows=legacy_members(parent)
        if not rows:raise FileNotFoundError(f"No completed corrective members: {parent}")
        return rows,dict(source=str(parent),finished_short=True,feature_weights=identity,
                         ordered_episode_metadata=[checksum(ep/"metadata.json") for ep in rows])
    obj=seal(parent)
    if obj["source_variant"]=="M-BC":
        if obj["source_weights"]!=identity:raise ValueError("Corrective source and feature encoder/low lineage differ")
    return [Path(m["episode"]) for m in obj["ordered_members"]],dict(source=str(parent),
        seal_sha256=checksum(parent/SEAL),feature_weights=identity)


def common_seal_jobs(root,make):
    for seed in (1701,1702,1703):
        parents=[root/f"D/r59/r59/seed{seed}/block0",*(root/f"D/main/M-BC/seed{seed}/block{b}" for b in range(1,8))]
        for parent in parents:
            state=parent/"actual.json"
            if not state.is_file() or int(read(state).get("episodes",0))<12:continue
            if parent.parent.parent.name=="M-BC" and parent.name!="block1":
                previous=int(parent.name.removeprefix("block"))-1
                gate=root/f"D/review/M-BC/block{previous}/review.json"
                if not gate.is_file() or seed not in read(gate)["next_seeds"]:continue
            name=f"F-corrective-seal-{parent.parent.parent.name}-{seed}-{parent.name}"
            yield make(name,"mm04_bc_members",["--parent",parent],parent/SEAL,
                [parent/"configuration.json",parent/"episodes/ep000011/result.json",
                 parent/"episodes/ep000011/replay.npz"],0,0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--parent",type=Path,required=True)
    args=parser.parse_args()
    if args.parent.resolve().parent.parent.parent.parent != (args.root/"D").resolve():
        raise ValueError("Unexpected parent location")
    seal(args.parent)
