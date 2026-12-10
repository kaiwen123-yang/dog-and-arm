"""DART uses observed residuals only; no interpolation across unobserved cells."""
import numpy as np
from scripts.mm09.common import *
from collections import defaultdict
def calibrate(j,d,cost):
    rows=defaultdict(list);parents=set()
    for k in j['sources']:
        r=result(k);assert r['split']=='train' and r['mode']=='dagger'
        parents.add(r['draw'])
        with np.load(locked(k,'data.npz')) as a:
            for ph in np.unique(a['phase']):
                mask=(a['phase']==ph)&a['valid']
                if mask.any():rows[r['i']%4,int(ph)].extend(a['residual'][mask])
    cnt=np.zeros((4,12),'i');cov=np.zeros((4,12,9,9))
    for cell,values in rows.items():
        cnt[cell]=len(values)
        if len(values)>1:
            base=np.asarray(values,'d')
            m=np.cov(base.T);ev,u=np.linalg.eigh(m)
            cov[cell]=(u*np.maximum(ev,0))@u.T
    with atomic(d/'calibration.npz') as f:np.savez(f,counts=cnt,cov=cov)
    return dict(counts=cnt.tolist(),draws=len(parents),eligible=int((cnt>1).sum()),sources=key(j['sources']))
def diagnose(j,d,cost):
    from scipy.spatial import cKDTree
    xx=[];yy=[];group=[];failure=defaultdict(int)
    for k in j['sources']:
        row=result(k);failure[row.get('failure') or 'complete']+=1
        if 'data.npz' not in row['files']:continue
        with np.load(locked(k,'data.npz')) as a:
            idx=np.flatnonzero(a['valid']&(a['phase']==2))[:-25:8]
            if not len(idx):continue
            xx.append(a['x'][idx]);group.extend([row['draw']]*len(idx))
            yy.append(np.stack([a['A'][idx+h] for h in (0,10,25)],1))
    if not xx:raise ValueError('no eligible approach history')
    x=np.concatenate(xx);y=np.concatenate(yy);g=np.asarray(group);stats={}
    for w in (111,121):
        z=x[:,:w];z=(z-z.mean(0))/z.std(0).clip(.005)
        vals=[]
        for parent in sorted(set(g)):
            mask=g!=parent
            if not mask.any():continue
            ix=cKDTree(z[mask]).query(z[~mask])[1]
            vals.extend(np.linalg.norm(y[~mask]-y[mask][ix],axis=-1))
        stats[str(w)]=np.quantile(vals,[.5,.95],axis=0).tolist() if vals else None
    return dict(conflict_p50_p95=stats,horizon_ms=[0,200,500],failures=dict(failure),parents=len(set(g)),n=len(g),
                next='relabel and re-check train16 once',source_key=key(j['sources']))
