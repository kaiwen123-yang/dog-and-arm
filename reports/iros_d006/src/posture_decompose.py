"""Paired FK decomposition of the observed TCP-to-handle error difference.

python -B "$G/src/posture_decompose.py" stay03:posture D005:long03_limited:limited
No physics integration. The intermediate pose is an algebraic term, not a trial.
"""
import json
import os
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from n6_check import load, sha, read


def analyze(candidate,reference):
    ma,ra,a=load(candidate)
    mb,rb,b=load(reference)
    for k in ('scene','task','load','friction','damping','params','arm','scale','root'):
        assert ma[k]==mb[k],k
    side=ma['scene']['side']
    old=Path(os.environ['G']).parent/'mm09-20261210'
    model=old/f'B/native-models/{side}.mjb'
    assert sha(model)==read(old/'lock.json')['models'][side]
    m=mj.MjModel.from_binary_path(str(model))
    d=mj.MjData(m)
    tcp=m.site('p4_grasp').id
    handle=m.site('door_single_'+('front' if side=='pull' else 'back')+'_handle').id
    hinge=m.joint('door_single_hinge').id

    def point(q):
        d.qpos[:]=q
        mj.mj_kinematics(m,d)
        t=d.site_xpos[tcp].copy()
        h=d.site_xpos[handle].copy()
        e=h-d.xanchor[hinge]
        e[2]=0.
        e/=np.linalg.norm(e)
        return t,h,np.array([[-e[1],e[0],0.],e,[0.,0.,1.]])

    n=min(len(a['applied']),len(b['applied']))
    ix=np.flatnonzero(np.isin(a['signals'][::10,0][:n],[4,5])&np.isin(b['signals'][::10,0][:n],[4,5]))
    rows=[]
    for j in ix:
        qa,qb=a['qpos'][j],b['qpos'][j]
        swap=qb.copy()
        swap[:7]=qa[:7]
        ta,ha,A=point(qa)
        tb,hb,B=point(qb)
        ts,_,_=point(swap)
        components=np.stack([A@(ts-tb),A@(ta-ts),A@(hb-ha),(A-B)@(tb-hb)])
        measured=a['signals'][10*j,8:11]-b['signals'][10*j,8:11]
        assert np.allclose(components.sum(axis=0),measured,rtol=0.,atol=1.e-9)
        rows.append(np.vstack([components,measured])*1000.)
    result=dict(candidate=candidate,reference=reference,source_trace=[ra['trace'],rb['trace']],
                physics_steps=0,training_updates=0,common_ticks=len(ix),axes=['tangential','radial','vertical'],
                order=['body_at_reference_arm','arm_at_candidate_body','handle_motion','basis_rotation','sum'],
                units='mm',scope='Matched native open/hold times only. Replace the six-DoF base pose first, then arm, handle, and the tangent basis. Order-dependent kinematic accounting, not a causal experiment.')
    if not len(ix):
        return result
    values=np.stack(rows)

    def snapshot(j):
        return dict(tick=int(ix[j]),from_open_tick=int(ix[j]-ra['sw']),terms=values[j].tolist())

    result.update(absolute_peaks=np.max(abs(values),axis=0).tolist(),
                  peak_body_tangential=snapshot(np.argmax(abs(values[:,0,0]))),
                  last_common=snapshot(-1))
    return result


if __name__=='__main__':
    print(json.dumps(analyze(*sys.argv[1:]),allow_nan=False))
