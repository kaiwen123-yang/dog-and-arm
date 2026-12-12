"""Causal drift diagnostic on the D004 force panels used in D006.
Frozen coefficients, no fitting or per-trial selection. One simulation trajectory is one row.
"""
import json,os,numpy as np
from pathlib import Path
from native5_check import read,sha
import axial as ax
G=Path(os.environ['G']);R=Path(os.environ['R'])
def check(name):
    job=G/'jobs'/name
    result=read(job/'result.json')
    assert sha(job/'result.json')==read(G/'receipts'/(name+'.json'))['result_sha']
    assert sha(job/'validation_plan.json')==result['plan']
    plan=read(job/'validation_plan.json')
    for k,h in result['files'].items():assert sha(job/(k+'.json'))==h
    assert not {r['root']for r in plan['train']}&{r['root']for r in plan['valid']}
    force={k:{m:res for m,res in stats.items() if m.endswith('_mean') or m=='analytic'}
        for k,stats in result['groups'].items()if k in ('loaded','active','moving','distinct_loaded','tail','high_pull25','novel_motion')}
    rows=[]
    for row in plan['valid']:
        if not row['task'].startswith('pull'):continue
        p=R/'jobs'/row['key']
        assert sha(p/'trace.npz')==row['trace'] and sha(p/'result.json')==row['receipt']
        with np.load(p/'trace.npz',allow_pickle=False)as a:
            c=a['control']
            i=int(np.flatnonzero(c[:,3]==4)[0])
            j=int(np.flatnonzero(c[:,3]>=6)[0]) if (c[:,3]>=6).any() else len(c)-1
            assert i==row['sw'] and j>i
            z,u=ax.features(a['sensor'],c,i,j)
            t=ax.reference({'qpos':a['qpos']},i,j,z)
        y=t[1:]-t[0]
        pr={'time':-.66704765120584*u['time']}
        for k in ax.H:
            f=np.diff(np.r_[0.,u[k]])/.02
            pr[k]=-.18781047*u[k]-.07461221*np.cumsum(abs(f)*f)*.02
        pr['tx9_linear']=-.42595920986534863*u['tx9']
        rows.append(dict(key=row['key'],root=row['root'],load=row['load'],sha=row['trace'],true_mm=float(y[-1]),
            initial_mm=float(t[0]),n=j-i,errors={k:[float(np.mean(abs(v-y))),float(v[-1]-y[-1]),float(max(abs(v-y)))]for k,v in pr.items()}))
    def metrics(rows):
        ans={}
        for k in rows[0]['errors']:
            e=np.array([r['errors'][k] for r in rows])
            ans[k]=dict(trajectory_mae_mm=e[:,0].mean(),terminal_mae_mm=abs(e[:,1]).mean(),worst_point_mm=e[:,2].max())
        return ans
    return dict(n=len(rows),pull_roots=len({r['root']for r in rows}),transfer=metrics(rows),
        strata={v:metrics([r for r in rows if r['load']==v])for v in sorted({r['load']for r in rows})},
        rows=rows,force=force,plan=result['plan'],overlap=plan['overlapping_windows'],latency=result['latency'],
        traces=result['trajectories'],roots=result['roots'])
print(json.dumps({n:check(n)for n in ('tx-eval','tx-shift')},allow_nan=False))
