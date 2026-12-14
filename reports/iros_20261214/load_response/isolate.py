"""Separate single-factor checks on P6 C01. No reuse of random roots as independent evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from pilot import nominal,run_one


def isolates():
    e=nominal()["env"]
    variations=[("mass_scale",.55),("mass_scale",1.9),("friction_Nm",.5),("friction_Nm",1.5),
                ("damping_Nms",.2),("damping_Nms",.7)]
    for i,(k,v) in enumerate(variations):
        yield dict(env=dict(e,slot=80+i,**{k:v}),profile="quiet",law="p6")
    for mode in ("resist","release","assist"):
        yield dict(env=dict(e,slot=86,torque_Nm=2.5),profile=mode,law="p6")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    jobs=[(opt.source.resolve(),opt.out.resolve(),c) for c in isolates()]
    with ProcessPoolExecutor(max_workers=2) as p:
        for row in p.map(run_one,jobs):
            print(row,flush=True)

