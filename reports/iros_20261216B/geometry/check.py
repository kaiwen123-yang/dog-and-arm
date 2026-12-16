"""Single-CPU comparison against the offline CUDA inverse solutions and measured history."""
from pathlib import Path as P
import csv
import hashlib
import json
import os
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from selector import arm_model,rank_local,refine,action_set,tangent

def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    assert len(os.sched_getaffinity(0))==1 and __debug__
    root=P('../iros-factor-20261216').resolve()
    sys.path.append(str(root/'src'))
    sys.argv=['check.py',str(root/'shadow')]
    import baseline_geometry as g
    fk=arm_model(g)
    sources={r['id']:r for r in csv.DictReader(open('sources.csv'))}
    poses=list(csv.DictReader(open('poses.csv')))
    n=len(poses)
    truth=[np.load('result1.npz'),np.load('result2.npz')]
    speed=[z['speed'] for z in truth]
    pred=[z['pred'] for z in truth]
    actual=np.full((n,2),np.nan)
    times=[]
    old=None
    lower,upper=g.limits
    req=np.empty((2,n,13))
    margin=np.empty_like(req)
    for i,r in enumerate(poses):
        k=r['id']
        if k!=old:
            with np.load(root/'films'/(k+'.npz'),allow_pickle=False) as z:
                film=z['sample']
            assert sha(film.tobytes())==sources[k]['film_sha256']
            old=k
        push=r['task'].startswith('push')
        names,actions=action_set(push)
        j=int(r['sample_step'])//10
        op=film[j].astype(float)
        assert op[0]==int(r['sample_step']) and op[65]
        q=op[24:30]
        # The measurements below are labels only, never used in the forecast.
        if j+25<len(film) and film[j+25,65]:
            data=film[j:j+26,24:30].astype(float)
            actual[i]=max(np.abs(data[12]-q).max()/.24,np.abs(data[25]-data[12]).max()/.26),np.abs(np.diff(data,axis=0)).max()/.02
        t,radius=tangent(op[32],push)
        B=Rotation.from_quat(op[[5,6,7,4]]).as_matrix()
        p0,A,J=fk(q)
        Jw=np.concatenate([B@J[:3],B@J[3:]],axis=0)
        for m in (0,1):
            v=speed[m][i]
            omega=(.5 if push else -1/6)*v
            begin=time.perf_counter_ns()
            L=rank_local(q,lower,upper,Jw,B,B@p0,(B@A)[:,2],t,radius,v,[0.,0.,omega],actions)
            middle=time.perf_counter_ns()
            X=refine(q,lower,upper,B,t,radius,v,omega,actions,L,fk)
            end=time.perf_counter_ns()
            assert np.max(abs(L['required']-pred[m][i]))<1e-8
            req[m,i]=X['required']
            margin[m,i]=X['margin']
            times.append([(middle-begin)*1e-6,(end-begin)*1e-6,(end-middle)*1e-6])
        if i%1500==0:
            print(i,flush=True)
    np.savez_compressed('checked.npz',required=req,margin=margin,observed=actual)
    timing=dict(unit='ms',measure=['first_order','with_refinement','refinement_only'],
                calls=len(times),percentiles=[50,95,99],local=np.percentile(times,[50,95,99],axis=0).tolist(),
                files={name:sha(P(name).read_bytes()) for name in ('selector.py','check.py','checked.npz')})
    P('timing.json').write_text(json.dumps(timing,indent=1))
    print(timing)


if __name__=='__main__':
    main()
