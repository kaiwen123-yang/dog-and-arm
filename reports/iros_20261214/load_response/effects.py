"""D54 postprocessing. Summaries of matched P6 development scenarios only.
Each original geometry/inertia draw is the unit, not each recorded physics step.
"""
from pathlib import Path
from collections import Counter
from statistics import median
import json
import math
from scenarios import LAWS,PROFILES,design


def med(a):
    return median(a) if a else None


def summarize(rows):
    d={(v['env'],v['profile'],v['law']):v for v in rows}
    assert len(rows)==len(d)==128
    env=design()
    pairs=[]
    outcome={}
    for i,e in enumerate(env):
        for law in LAWS:
            quiet=d[i,'quiet',law]
            a=d[i,'release',law]
            b=d[i,'resist',law]
            j=str(a["off_tick"])
            z=dict(root=i,law=law,split=e['split'],quiet=quiet['pass_p6'],
                   reached=j in a['marks'],paired_300=False)
            assert a['marks'].get(j)==b['marks'].get(j)
            assert a['opening']==b['opening']
            if not z['reached']:
                assert a['digest']==b['digest']
            else:
                # Force and qpos/qvel logged with the native P6 step-start clock.
                A={q[0]-a['off_tick']:q[1:]for q in a['change_samples']}
                B={q[0]-b['off_tick']:q[1:]for q in b['change_samples']}
                assert A[-1]==B[-1]
                assert A[0][1:]==B[0][1:]
                z["initial_speed_deg_s"]=math.degrees(A[-1][3])
                for k in (9,49,149):
                    if k in A and k in B:
                        z[str(k*2)+"ms"]=dict(
                            speed_diff_deg_s=math.degrees(A[k][3]-B[k][3]),
                            angle_diff_deg=math.degrees(A[k][2]-B[k][2]),
                            tcp_diff_mm=A[k][1]-B[k][1],net_diff_N=A[k][0]-B[k][0])
                z["paired_300"]=min(a["post300"][3],b["post300"][3])==150
            pairs.append(z)
    for s in ('inner','shift','all'):
        group=[i for i,e in enumerate(env) if e['split']==s or s=='all']
        outcome[s]={}
        for law in LAWS:
            qs=[x for x in pairs if x['law']==law and x['root'] in group]
            gains={};lost={}
            for profile in PROFILES[1:]:
                gains[profile]=[i for i in group if d[i,profile,law]['pass_p6'] and not d[i,'quiet',law]['pass_p6']]
                lost[profile]=[i for i in group if not d[i,profile,law]['pass_p6'] and d[i,'quiet',law]['pass_p6']]
            def rows_for_method():
                return [d[i,p,law] for i in group for p in PROFILES]
            block=rows_for_method()
            outcome[s][law]=dict(success=sum(y['pass_p6'] for y in block),n=len(block),
                quiet_ok=[i for i in group if d[i,'quiet',law]['pass_p6']],gain_over_quiet=gains,
                loss_from_quiet=lost,fail=dict(Counter(y['failure']for y in block if not y['pass_p6'])),
                complete_300=sum(y["paired_300"] for y in qs),
                paired_median_later_speed_change_deg_s={t:med([y[t]["speed_diff_deg_s"]for y in qs if t in y])
                    for t in ("18ms","98ms","298ms")})
    return dict(outcome=outcome,pairs=pairs,sign="abrupt minus smooth",units="start of physical interval")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(summarize(json.loads(Path(__file__).with_name("trials.json").read_bytes())),indent=1,allow_nan=False))

