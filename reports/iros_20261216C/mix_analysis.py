"""Extract the complete two-task matched push study once. Read only."""
import json,numpy as np,hashlib,statistics as st,itertools
from pathlib import Path as P
read=lambda f:json.loads(P(f).read_bytes())
assert read('delivery/mix.done.json')['received']==358
cases=[]
for i in list(range(1301,1309))+list(range(1311,1319)):
    task='push15'if i<1311 else 'push25'
    for p in ['quiet','sustain','release','reverse']:
        a=[]
        for k in range(5):
            uid=f'mix{k}-{task}-{i}-both-{p}-p6'
            r=read('receipts/'+uid+'.json')
            fam=r['case']
            if k==0:ref=r
            assert r['prefix']==ref['prefix']and r['initial']==ref['initial'] and fam['env']==ref['case']['env']
            with np.load('snapshots/'+uid+'.npz',allow_pickle=False) as tr:
                x=tr['x'];y=tr['door']
                assert r['trace_sha']==hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
                t=r['off_tick'];f=y[t:min(r['open_steps'],t+46),3]
                tv=float(np.abs(np.diff(f)).sum()) if len(f)==46 and p=='reverse'else None
            ev=dict(r['events'])
            hold=ev['hold']-ev['open'] if 'hold'in ev else None
            a.append(dict(variant=k,full=r['pass_strict'],ok=r['pass_strict']and not r['off_fingers'],fail=r['failure'],
                last=r['last'],grasp=r['contact_trace_sha'],decision=r['decision_sha'],hold_s=hold,force=r['peak_N'],
                tv90=tv,off=r['off_fingers'],end=r['door_deg'],elapsed=r['steps']*.002))
        for b,c in [(0,3),(2,4)]:
            assert a[b]['grasp']==a[c]['grasp'] and a[b]['decision']==a[c]['decision']
        cases.append(dict(slot=i,task=task,profile=p,arms=a))
summary={}
for t in ['all','push15','push25']:
    v=[q for q in cases if t=='all'or q['task']==t]
    roots=sorted(set(q['slot'] for q in v))
    common=[q for q in v if all(a['tv90'] is not None for a in q['arms'])]
    same=[q for q in v if all(a['hold_s']is not None for a in q['arms'])]
    rec=dict(conditions=len(v),roots=len(roots),tv_n=len(common),hold_n=len(same),comparisons={})
    for k in ['ok','full']:rec[k]=[sum(q['arms'][j][k]for q in v)for j in range(5)]
    rec['profiles']={p:[sum(q['arms'][j]['ok']for q in v if q['profile']==p)for j in range(5)] for p in set(q['profile']for q in v)}
    rec['median_tv90']=[st.median(q['arms'][j]['tv90']for q in common)for j in range(5)] if common else []
    rec['mean_hold']=[st.mean(q['arms'][j]['hold_s']for q in same)for j in range(5)] if same else []
    for j in range(4):
        diff=lambda q:int(q['arms'][4]['ok'])-int(q['arms'][j]['ok'])
        change=[sum(diff(q)for q in v if q['slot']==i)for i in roots]
        ext=sum(abs(sum(k*b for k,b in zip(signs,change)))>=abs(sum(change)) for signs in itertools.product([-1,1],repeat=len(roots)))
        rec['comparisons'][j]=dict(wins=[str(q['slot'])+'-'+q['profile']for q in v if diff(q)>0],loss=[str(q['slot'])+'-'+q['profile']for q in v if diff(q)<0],
            change=change,reference_p=ext/(2**len(roots)))
    summary[t]=rec
print(json.dumps(dict(summary=summary,cases=cases),indent=1,allow_nan=False))
