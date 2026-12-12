"""D006 portable simulation observer. No engine, scene, judge, contact or ground truth access.
Only NumPy is required. Outputs are estimates, never the native 2 ms acceptance check.
"""
from collections import deque
from pathlib import Path
import hashlib
import math
import numpy as np
from effort_dynamic import integrated
from effort_proxy import OFF, SCALE, tcp_jacobian
try:
    from scipy.special import erf
except ImportError:
    def erf(x):
        return np.fromiter((math.erf(z) for z in x.flat), dtype=np.float32, count=x.size).reshape(x.shape)

ROOT = Path(__file__).resolve().parent
MODEL_SHA = 'de7180efbd7a8f7e6ab30a9dfc3ab0aae4963cca7abe2fba34d8a34267b2f205'
SEEDS = (4101,4102,4103)

def read_npz(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Unrecognized data: '+path.name)
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def smooth(x):
    x = min(max(x,0.),1.)
    return x**3*(10.-15.*x+6.*x*x)

def features(p, u):
    e = p[:,16:22]-OFF-SCALE*u[:,16:22]
    return np.c_[p[:,16:23], p[:,39:46], u[:,16:23], e, p[:,:12], p[:,23:39],
                 p[:,46:52], u[:,:16]].astype(np.float32)

def force_skip(p, u, enabled):
    i,j = p[-2],p[-1]
    return integrated(i[16:22],i[39:45],i[49:52],j[16:22],j[39:45],j[49:52],
                      u[-2,16:22],u[-1,16:22],bool(enabled))[1]

def predict(values, f, name, w):
    """Apply one frozen residual network to one causal history."""
    def linear(x,prefix):
        return x @ w[prefix+'.weight'].T + w[prefix+'.bias']
    def norm(x,prefix):
        y=x-x.mean(-1,keepdims=True)
        return y / np.sqrt((y*y).mean(-1,keepdims=True)+1.e-5)*w[prefix+'.weight']+w[prefix+'.bias']
    h=int(name[-1])
    x=np.clip((values[-h:]-w['mean'])/w['std'],-10.,10.)
    aux=np.zeros((h,3),np.float32)
    aux[-1]=f
    if name.startswith('body'):
        aux[:]=f
        inp=np.concatenate((x,aux),axis=1)
        a=np.einsum('och,hc->o',w['0.weight'],inp)+w['0.bias']
        a=linear(a/(1.+np.exp(-a)),'3')
        return linear(a/(1.+np.exp(-a)),'5')+aux[-1]
    x=linear(np.concatenate((x,aux),axis=1),'inp')+w['pos'][0]
    for i in range(2):
        b='blocks.'+str(i)+'.'
        q,k,v=linear(norm(x,b+'pre'),b+'qkv').reshape(h,3,4,8).transpose(1,2,0,3)
        score=q@k.transpose(0,2,1)/np.float32(math.sqrt(8.))
        score=np.where(w[b+'future'],-np.inf,score)
        a=np.exp(score-score.max(axis=-1,keepdims=True))
        y=(a/a.sum(axis=-1,keepdims=True))@v
        x=x+linear(y.transpose(1,0,2).reshape(h,32),b+'project')
        y=linear(norm(x,b+'ff.0'),b+'ff.1')
        x=x+linear(.5*y*(1+erf(y/np.float32(math.sqrt(2.)))),b+'ff.3')
    return linear(norm(x[-1], 'head.0'),'head.1')+aux[-1]

class Observer:
    """Call step at 50 Hz before the next action. Reset at every episode boundary.
    The reference cursor is a supplied command, independent of true door angle or stage.
    """
    def __init__(self, fast='body5', accumulated='tx9'):
        for name in (fast, accumulated):
            if name not in ('body5','body9','tx5','tx9','analytic'):
                raise ValueError(name)
        self.fast=fast
        self.accumulated=accumulated
        weights=read_npz(ROOT/'history_weights.npz',MODEL_SHA)
        self.nets={}
        for name in {fast, accumulated}-{'analytic'}:
            self.nets[name]=[]
            for seed in SEEDS:
                prefix=f'{name}.{seed}.'
                self.nets[name].append({k[len(prefix):]:v for k,v in weights.items() if k.startswith(prefix)})
        self.reset()

    def reset(self):
        self.buffer=deque(maxlen=9)
        self.distance=0.
        self.started=False

    def step(self, proprioception, previous_target, interpolated_previous, opening_cursor=None):
        p=np.asarray(proprioception,dtype=float)
        u=np.asarray(previous_target,dtype=float)
        if (p.shape!=(52,) or u.shape!=(23,) or not np.isfinite(p).all() or
            not np.isfinite(u).all() or interpolated_previous not in (0,1)):
            self.reset()
            raise ValueError('Expected valid 52-state, 23-target and prior interpolation bit')
        if opening_cursor is not None:
            if not isinstance(opening_cursor,(int,np.integer)) or opening_cursor<0:
                raise ValueError('Provide nonnegative nominal cursor or None')
            if opening_cursor==0 and len(self.buffer)<8:
                raise ValueError('Prime with at least 8 previous observations before opening')
            if opening_cursor>0 and not self.started:
                raise ValueError('Missing opening start')
        self.buffer.append((p.copy(),u.copy()))
        if len(self.buffer)<9:return None
        P,U=map(np.stack,zip(*self.buffer))
        f=force_skip(P,U,interpolated_previous)
        x=features(P,U)
        out={'analytic':f}
        for name,nets in self.nets.items():
            out[name]=np.mean([predict(x,f,name,w).astype(float) for w in nets],axis=0)
        if opening_cursor is None:
            self.started=False
            self.distance=0.
        elif opening_cursor==0:
            self.started=True
            self.distance=0.
        before=self.distance
        gain=0.
        if self.started and opening_cursor>0:
            gain=smooth((before-1.1)/3.1)*smooth((opening_cursor-91)/42.)
            z=tcp_jacobian(P[-2,16:22])[2][:,-1]
            axial=float(out[self.accumulated]@z)
            self.distance+=.02*(.18781047*axial+.07461221*abs(axial)*axial)
        return dict(fast_force_N=out[self.fast],accumulated_force_N=out[self.accumulated],
                    previous_displacement_mm=before,displacement_mm=self.distance,
                    response=gain,analytical_force_N=f)

