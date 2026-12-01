"""Recover the integration state and the real policy history at the recorded final opening state."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .history import DeskHistory


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def recover(scene, opening, reference, manifest, output):
    run = json.loads((opening/"simulation.json").read_text())
    judge = json.loads((opening/"judge.json").read_text())
    if not judge["success"] or mj.__version__ != run["mujoco"] or run["scene_sha256"] != digest(scene):
        raise ValueError("Expected original successful opening scene and physics engine")
    if digest(reference) != run["reference_sha256"] or digest(manifest) != run["source_policy_manifest_sha256"]:
        raise ValueError("Opening source mismatch")
    with np.load(opening/"trajectory.npz") as f:
        observed = f["qpos"]
    with np.load(opening/"commands.npz") as f:
        targets = f["target7"]
    with np.load(reference) as f:
        quat = f["qpos"][0,3:7]
    model = mj.MjModel.from_xml_path(str(scene))
    data = mj.MjData(model)
    h = DeskHistory(json.loads(manifest.read_text()), quat)
    names = [f"piper_joint{i}" for i in range(1,7)] + [f"piper_gripper_joint{i}" for i in (1,2)]
    qidx = [model.joint(n).qposadr.item() for n in names]
    vidx = [model.joint(n).dofadr.item() for n in names]
    aids = [model.actuator(n+"_motor").id for n in names[:7]]
    data.qpos[:] = observed[0]
    mj.mj_forward(model,data)
    peak = 0.
    for i,target in enumerate(targets):
        q,v = data.qpos[qidx],data.qvel[vidx]
        h.update(q[:6],q[6]-q[7],v[:6],v[6]-v[7])
        servo = target.copy()
        servo[-1] *= .5
        for _ in range(10):
            data.ctrl[aids] = servo + data.qfrc_bias[vidx[:7]] / model.actuator_gainprm[aids,0]
            mj.mj_step(model,data)
        h.applied_target(target)
        peak = max(peak,float(np.max(np.abs(observed[i+1]-data.qpos))))
    if len(targets)+1 != len(observed) or peak > 1e-9:
        raise ValueError(f"Replay failed to reproduce original opening states: {peak}")
    output.mkdir(parents=True,exist_ok=False)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mj.mj_stateSize(model,spec))
    mj.mj_getState(model,data,integration,spec)
    np.savez(output/"opening_terminal.npz",integration=integration,qpos=data.qpos,qvel=data.qvel,
             qfrc_bias=data.qfrc_bias,history=h.rows,previous=h.previous,root_quat=quat,
             opening_manifest_sha256=digest(manifest),source_time_s=data.time)
    report=dict(source_opening_trajectory_sha256=digest(opening/"trajectory.npz"),
                source_commands_sha256=digest(opening/"commands.npz"),source_judgement_sha256=digest(opening/"judge.json"),
                source_path=str(opening.resolve()),max_abs_error_all_qpos=peak,compared_states=len(observed),
                simulator=mj.__version__,time_s=data.time,final_qpos=data.qpos.tolist(),final_qvel=data.qvel.tolist(),
                snapshot_sha256=digest(output/"opening_terminal.npz"))
    (output/"recovery.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("scene","opening","reference","manifest","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    recover(a.scene,a.opening,a.reference,a.manifest,a.output)
