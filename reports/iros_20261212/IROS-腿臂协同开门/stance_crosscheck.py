"""Recheck on 32 additional training postures. Reuses stance_scan.py as a library."""
import csv
from pathlib import Path
import hashlib
import json
import subprocess


def local():
    src = Path(__file__).resolve()
    library = src.with_name("stance_scan.py")
    expected = json.loads(src.with_name("stance_meta.json").read_text())
    assert hashlib.sha256(library.read_bytes()).hexdigest() == expected["script_sha256"]
    # Import the study class without starting the scan.
    code = library.read_text(encoding="utf-8").split('if __name__ == "__main__"')[0]
    code += "\n" + src.read_text(encoding="utf-8")
    run = ["ssh", "-o", "BatchMode=yes", "d54",
           "cd /root/autodl-tmp/dog-and-arm-mm10-replan && "
           "source /root/autodl-tmp/mm10-replan-20261211/env.sh && "
           "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
           "NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' && "
           "nice -n 19 python -B -"]
    resp = subprocess.run(run, input=code.encode(), stdout=subprocess.PIPE, check=True)
    info = json.loads(resp.stdout)
    for path,sha in info["inputs"].items():
        assert expected["sha256"][path] == sha
    with src.with_name("stance_crosscheck.csv").open("w", encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(info["rows"][0]))
        writer.writeheader()
        writer.writerows(info["rows"])
    print("postures",len(info["rows"]))


def run_cases():
    checks = []
    for side in ("pull","push"):
        study = Study(side)
        m, d = study.m, study.d
        proposal = (10,0,0) if side == "pull" else (-5,-10,0)
        geom, obs = (38,88) if side == "pull" else (45,2)
        assert "FOOT_LINK" in m.body(m.geom_bodyid[geom]).name
        mid = m.geom_dataid[geom]
        start = m.mesh_vertadr[mid]
        verts = m.mesh_vert[start:start+m.mesh_vertnum[mid]].astype(float)
        for i in range(4,36):
            path = OLD / "jobs" / f"clean-{i:04}"
            job = json.loads((path / "result.json").read_text())
            if not job["task"].startswith(side):
                continue
            assert job["success"] and job["split"] == "train" and job["mode"] == "clean"
            motion = path / "motion.npz"
            sha = digest(motion)
            assert sha == job["files"]["motion.npz"]
            goal = int(job["task"][4:])
            events = {e["phase"]:e["time_s"] for e in job["event_log"]}
            with np.load(motion) as record:
                q, t = record["qpos"],record["t"]
            first, last = np.searchsorted(t+1e-9,[events["grasp"],events["hold"]])
            study.anchor = q[first].copy()
            # Measured teacher joints. Only this named closest pair is checked in the time series.
            gap, gain = (1e6,0),(0.,0)
            for k in range(first,last+1):
                d.qpos[:] = q[k]
                mj.mj_fwdPosition(m,d)
                dist = mj.mj_geomDistance(m,d,geom,obs,2.,None)*1000.
                g = study.response(d.qpos[study.q])[0]
                if g > gain[0]:
                    gain = g, float(np.degrees(q[k,-1]))
                if dist < gap[0]:
                    gap = dist, k
            d.qpos[:] = q[gap[1]]
            mj.mj_fwdPosition(m,d)
            world = verts @ d.geom_xmat[geom].reshape(3,3).T+d.geom_xpos[geom]
            rel = (world-d.geom_xpos[obs])@d.geom_xmat[obs].reshape(3,3)
            vertex = np.linalg.norm((abs(rel)-m.geom_size[obs]).clip(min=0.),axis=1).min()*1000.
            radius = np.linalg.norm(world[:,:2]-d.qpos[:2],axis=1).max()*1000.
            row = dict(task=job["task"],draw=job["draw"],n=int(last-first+1),
                       teacher_peak_deg_mm=rounded(gain[0]),teacher_peak_at_deg=rounded(gain[1]),
                       pair=f"{geom}-{obs}",teacher_gap_mm=rounded(gap[0]),
                       vertex_upper_mm=rounded(vertex),wheel_radius_bound_mm=rounded(radius))
            for label,point in [("nominal",(0,0,0)),("candidate",proposal)]:
                study.station(point)
                ref = OUT["grid"][-2 if goal == 15 else -1]
                assert goal == ref["goal_deg"]
                for key in ("complete","gain_deg_mm","margin_deg","base_gap_mm"):
                    row[label+"_"+key] = ref[key]
            row["motion_sha256"] = sha
            checks.append(row)
    assert len(checks)==32
    print(json.dumps(dict(inputs=OUT["sha256"],rows=checks), allow_nan=False))


if __name__ == "__main__" and __file__ != "<stdin>":
    local()
elif __name__ == "__main__":
    import numpy as np
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    from p6_arm import Arm
    from p6_scene import settings
    assert mj.__version__ == "3.3.0"
    OLD = Path("/root/autodl-tmp/mm09-20261210")
    LOCK = json.loads((OLD.parent / "mm08-20261210/splits/lock.json").read_text())
    OUT = dict(sha256={},inputs={},counts={},grid=[],profile=[],checks=[],stress=[],jacobian={})
    run_cases()
