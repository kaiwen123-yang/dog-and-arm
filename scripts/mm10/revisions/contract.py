"""Versioned codec repair. No changes to the native actuator, MM09 policy, or probes."""
import numpy as np
from contextlib import ExitStack
from unittest.mock import patch
from scripts.mm10 import learning10 as learn
from scripts.mm10 import plant10 as plant
from scripts.mm10.runtime10 import *
from scripts.mm09 import common as c
def delta(prev,y,scale):
    # Unit interval covers the actual command range even during look0's posture blend.
    z=np.arcsinh((y-prev)*scale/.028)/np.arcsinh(2*scale/.028)
    return np.clip(z,-1,1),np.abs(z)>1
def invert(prev,z,scale):
    return np.clip(prev+.028*np.sinh(z*np.arcsinh(2*scale/.028))/scale,-1,1)
original=learn.decode
def decode(head,y,x,e,mp,side):
    if head=='A':return original(head,y,x,e,mp,side)
    off=mp.offset[16:22];sc=mp.scale[16:22]
    prev=x[68:74] if np.any(x[52:75]) else (x[16:22]-off)/sc
    cmd=y.copy();info=[0.,0.,0.]
    if head=='Bcmd':
        cmd[2:8]=invert(prev,y[2:8],sc)
    else:
        assert head=='K'
        seed=off+prev*sc
        val,pos,ang=learn.fk(side).solve(y[2:8],e,seed)
        if pos>.002 or ang>.02:val=seed
        cmd[2:8]=np.clip((val-off)/sc,-1,1)
        info=[pos,ang,float(np.max(abs(val-seed))>.028)]
    return cmd,info
def feedback(j,d,cost):
    from scripts.mm10.vision10 import learn as train
    return train(j,d,cost)
def trial(j,d,cost):
    # Old data and first attempts continue using the exact former modules.
    with patch.object(learn,'encode_local',delta),patch.object(learn,'decode',decode):
        if j['kind'] in ('fit','dataset'):return learn.train(j,d,cost)
        if j['kind']=='codec':
            r=plant.simulate(j,d,cost)
            with np.load(d/'motion.npz') as a:
                z=a['trace']
                diff=np.abs(z[:,8:14]-z[:,26:32])
                r['actual_command_delta_max']=np.max(diff,0)
                r['teacher_step_peak_normalized']=np.max(np.abs(np.diff(z[:,8:14],axis=0)),0)
            return r|dict(contract=j['contract'],original=j['parents'][0])
        return plant.simulate(j,d,cost)
def validate_algebra():
    rng=np.random.default_rng(1901)
    for k in (0,2):
        with np.load(c.locked(f'clean-{k:04}','data.npz')) as a:
            p=a['x'][1:,68:74];y=a['A'][1:,2:8];s=a['scale']
            encoded,_=delta(p,y,s)
            assert np.max(abs(invert(p,encoded,s)-y))<2e-7
            assert np.max(abs(y-p)*s)>.028
    print('reversible command deltas, pull and push')
if __name__=='__main__':validate_algebra()
