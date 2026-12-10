"""Validate selected B0 simulation volume membership, numeric content and replay access on D54."""
from scripts.mm08.io8 import *
import zipfile,io
import numpy as np
import mujoco as mj
def main():
    base=R/"storage/B0-hot";results=[]
    for group in read(base/"b0-restore-map.json"):
        path=base/(group["volume"]+".zip")
        assert path.name in ("0010.zip","0011.zip") and sha(path)==group["sha256"] and path.stat().st_size==group["bytes"]
        expected={x["member"]:x for x in group["files"]}
        logical={x["logical"]:x["member"] for x in group["files"]}
        assert all(expected[x["member"]]["sha256"]==x["sha256"] for x in group["files"])
        assert all(s.startswith("results/raw_large/b0/") and ".." not in s for s in logical)
        pairs=[];replay=[]
        with zipfile.ZipFile(path) as z:
            assert len(z.namelist())==len(expected) and set(z.namelist())==set(expected)
            def array(member):return np.load(io.BytesIO(z.read(member)),allow_pickle=False)
            for name,x in expected.items():
                b=z.read(name)
                assert len(b)==x["bytes"] and hashlib.sha256(b).hexdigest()==x["sha256"]
                assert np.load(io.BytesIO(b),allow_pickle=False).dtype.kind in 'biufc'
            for key0 in logical:
                if not key0.endswith("/qpos.npy") or key0[:-8]+"physics_step.npy" not in logical:continue
                a=array(logical[key0]);steps=array(logical[key0[:-8]+"physics_step.npy"])
                assert len(a)==len(steps) and np.all(np.diff(steps)>0) and np.isfinite(a).all()
                pairs.append(key0)
                if not replay and a.shape[1]==32 and len(a)>20:
                    side="pull" if "/pull/" in key0 else "push"
                    m=mj.MjModel.from_binary_path(str(O/"B/native-models"/(side+".mjb")))
                    assert m.nq==a.shape[1] and mj.__version__=="3.3.0"
                    d=mj.MjData(m)
                    for j in range(17):
                        d.qpos[:]=a[j];d.time=float(steps[j])*.002;mj.mj_kinematics(m,d)
                        v=d.site_xpos[m.site("p4_grasp").id].copy()
                        assert np.isfinite(v).all()
                        replay.append(v.tolist())
            assert replay
        results.append(dict(volume=group["volume"],sha256=sha(path),bytes=path.stat().st_size,index_entries=len(group["files"]),
            physical_members=len(expected),paired_arrays=len(pairs),kinematic_frames=len(replay),sample_tcp_sha=key(replay),
            scope="read all members, verify dtype and SHA, match qpos and step pairs, check 17 stored frames with native kinematics. No action or integration."))
        print(results[-1],flush=True)
    write(R/"storage/b0-restore-check.json",dict(at=now(),volumes=results))
if __name__=="__main__":main()
