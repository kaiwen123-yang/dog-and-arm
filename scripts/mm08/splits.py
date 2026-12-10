"""Order and hash every registered scenario before consuming any label."""
import numpy as np
from scripts.mm08.io8 import *
from scripts.mm07.common import TASKS as PAIRS
SIZES=dict(train=5600,diagnostic=512,dev=384,confirmation=768,final=100,perception_dev=128,perception_confirm=128,teacher_qualification=256)
def draw(name,i):
    pose,view,physics=[np.random.default_rng(v) for v in np.random.SeedSequence([REG["draw_streams"][name],i]).spawn(3)]
    side,goal=PAIRS[i%4]
    x,y=pose.uniform(-.04,.04,2);yaw=pose.uniform(-4,4)
    if name=="train" and i>=512:
        yaw=(-20,-10,-4,4,10,20)[((i-512)//4)%6]+pose.uniform(-.25,.25)
    return dict(id=f"MM08-{name}-{i:06}",scene="tr_nominal",split=name,draw_index=i,side=side,goal=goal,
        perturbation=dict(dx=x,dy=y,yaw=yaw),panel_rgb=view.uniform(.25,.85,3).tolist(),floor_rgb=view.uniform(.55,.82,3).tolist(),
        floor_seed=int(view.integers(2**31)),light=view.uniform(.87,1.13),physics_stream=int(physics.integers(2**31)),
        physics_recipe="nominal",look="look0",size=128,role="teacher",method="P6",nominal_yaw=bool(abs(yaw)<=4))
def freeze():
    import mujoco
    assert mujoco.__version__=="3.3.0" and sha(REPO/REG["formal"]["judge_path"])==REG["formal"]["judge_sha256"]
    known=set();indexes={}
    for name,n in SIZES.items():
        a=[draw(name,i) for i in range(n)]
        for row in a:
            k=key([row["side"],row["goal"],row["perturbation"]])
            assert k not in known
            known.add(k)
        p=R/"splits"/(name+".json");seal(p,a)
        indexes[name]=dict(n=n,sha=sha(p),root=REG["draw_streams"][name])
    pinned={r["path"]:r["sha256"] for r in read(PLAN/"storage_index.json")["minimum_protected"]}
    models={}
    for k,h in REG["baseline_final"].items():
        _,fam,seed,u,_=k.split("/")
        p=O/f"L2/{fam}/{seed}/deploy-u{int(u[1:]):07}.pt"
        assert sha(p)==pinned[str(p)]==h
        models[k]=h
    early=O/"L2/A/1702/deploy-u0065536.pt"
    assert sha(early)==pinned[str(early)]
    models["A1702/u65536"]=sha(early)
    for side in ("push","pull"):
        p=O/f"B/native-models/{side}.mjb"
        assert sha(p)==pinned[str(p)]==sha(R/f"B/native-models/{side}.mjb")
        models[side]=sha(p)
    files=[REPO/f for f in ("scripts/p6_arm.py","scripts/multimodal/correction_teacher.py","scripts/multimodal/obs_native.py","scripts/mm07/native.py",REG["formal"]["judge_path"])]
    files+=sorted((REPO/"config").rglob("*.yaml"))
    seal(R/"splits/lock.json",dict(panels=indexes,physical_unique=len(known),generator=sha(__file__),numpy=np.__version__,
          backend=mujoco.__version__,models=models,source={str(p.relative_to(REPO)):sha(p) for p in files},
          kinematic=sha(R/"A/kinematic.json"),registration=sha(PLAN/"registration.json"),hardware_commands=0))
    print("sealed",len(known),len(models))
if __name__=="__main__":freeze()

