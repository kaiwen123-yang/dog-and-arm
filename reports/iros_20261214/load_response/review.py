"""Recompute the pilot tables from the on-disk simulation receipts, no simulator required."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import hashlib
import json
import math
import sys
from scenarios import DT,LAWS,PROFILES,cases,design,torque

HERE=Path(__file__).resolve().parent


def source_key():
    return hashlib.sha256(b"".join((HERE/n).read_bytes().replace(b"\r\n",b"\n")
                                   for n in ("scenarios.py","feedback.py","pilot.py"))).hexdigest()


def full(rows):
    return [v for v in rows if v["pass_p6"]]


def summarize(rows):
    z=dict(n=len(rows),success=len(full(rows)),
           failures=dict(Counter(v["failure"] for v in rows if not v["pass_p6"])),
           steps=sum(v["steps"] for v in rows))
    for k in ("peak_N","tcp_mm","drift_mm","tilt_deg","release_peak_N"):
        z["median_"+k]=median(v[k] for v in rows)
    z["mean_raw_force_error_N"]=sum(v['mean_error_N'][0]*v['loaded_windows'] for v in rows if v['mean_error_N'])/max(1,sum(v['loaded_windows']for v in rows))
    return z


def main(rows):
    assert __debug__
    env=design()
    expected={(x["env"]["slot"],x["profile"],x["law"])for x in cases()}
    data={(r["env"],r["profile"],r["law"]):r for r in rows}
    assert len(data)==len(rows)==128 and set(data)==expected
    assert len({r["initial"]for r in rows})==8
    code={r['code']for r in rows}
    assert len(code)==1
    for (i,p,m),r in data.items():
        e=env[i]
        assert r['steps']>0 and r['env']==i and r['name']==f"{i:02d}-{p}-{m}"
        assert abs(r["hinge_inertia"]-2.864512*e["mass_scale"])<1e-9
        assert r['pass_p6']==(r['failure'] is None and len(r['events'])==13)
        if r['pass_p6']:
            assert r['tcp_mm']<=5.0000001 and 23<=r['door_deg']<=27
        n=r['steps']-r['opening'] if r['opening'] is not None else 0
        total=sum(torque(e,p,k) for k in range(min(n,r['off_tick']+e['slow_fall']+1)))*DT
        assert math.isclose(total,r["applied_impulse_Nms"],abs_tol=1e-9)
        if r["post300"]:
            assert r["post300"][3]==min(150,n-r["off_tick"])
        if m=="p6":assert r["request_start"] is None
        if m=="arm":assert max(r['pose_peak'])==0
        if m=="body":assert r["shift_peak_mm"]==0
    reached=prefix=0
    for i in range(8):
        e=env[i]
        roots=[r for r in rows if r['env']==i]
        assert len({r["initial"] for r in roots})==1
        assert len({r["opening"] for r in roots})==1
        assert len({r["marks"].get("0") for r in roots})==1
        for m in LAWS:
            family=[data[i,p,m]for p in PROFILES]
            assert len({r["marks"].get(str(e["onset"]))for r in family})==1
            sustain,drop=data[i,"resist",m],data[i,"release",m]
            k=str(drop["off_tick"])
            assert sustain["marks"].get(k)==drop["marks"].get(k)
            if k in drop["marks"]:
                prefix+=1
                if min(sustain["post300"][3],drop["post300"][3])==150:
                    reached+=1
            else:
                assert sustain["digest"]==drop["digest"]
    out=dict(source=next(iter(code)),roots=8,all=summarize(rows),
             matched_until_drop=prefix,paired_300ms=reached,
             by_method={},by_profile={},by_split={},vs_p6={},contrasts=[])
    for m in LAWS:
        use=[r for r in rows if r["law"]==m]
        out["by_method"][m]=summarize(use)
        out["vs_p6"][m]=dict(gain=[],loss=[],changed=0)
        v=out['vs_p6'][m]
        for r in use:
            other=data[r["env"],r["profile"],'p6']
            v["changed"]+=int(other["digest"]!=r["digest"])
            if other["pass_p6"]!=r["pass_p6"]:
                v["gain" if r["pass_p6"] else "loss"].append(r["name"])
    for p in PROFILES:
        out["by_profile"][p]={m:len(full([r for r in rows if r["profile"]==p and r['law']==m]))for m in LAWS}
    for s in ["inner","shift"]:
        out["by_split"][s]={m:len(full([r for r in rows if env[r["env"]]["split"]==s and r["law"]==m])) for m in LAWS}
    for i in range(8):
        for p in PROFILES:
            block=[data[i,p,m] for m in LAWS]
            x=[int(v['pass_p6']) for v in block]
            out["contrasts"].append(dict(env=i,profile=p,order=list(LAWS),passed=x,
                joint_exclusive=bool(x[3] and not any(x[:3])),mixed=x[3]-x[2]-x[1]+x[0],
                reached_force=[int(v["applied_peak_Nm"]>0) for v in block]))
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    rows=json.loads((HERE/"trials.json").read_bytes())
    summary=main(rows)
    print(json.dumps(summary,indent=1,sort_keys=True,allow_nan=False))

