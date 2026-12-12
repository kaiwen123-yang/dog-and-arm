"""IROS development experiment. D54 MM10 frozen tree. No training, no DB or file writes.
Run with python -B - <thisfile, CPU only, after sourcing mm10 env.sh. Results on stdout.
Engineering split ONLY. Allowed current geometry oracle, template clock; no live judge used for control.
"""
import os, sys, time, json, hashlib, subprocess as sp
from pathlib import Path
import numpy as np
from scripts.mm10 import vision10 as vn, plant10 as plant, runtime10 as rt
from scripts.mm09 import native as n
from scripts.multimodal import obs_native as worldsrc
import mujoco as mj
from unittest.mock import patch
from collections import Counter
import gc
repo=Path('/root/autodl-tmp/dog-and-arm-mm10-replan')
rev='377938e5b0c9246d6e9b3c1adc3dd39856c56a2d'
assert Path.cwd()==repo and mj.__version__=='3.3.0' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert sp.check_output(['git','rev-parse','HEAD'],text=True).strip()==rev
assert not sp.check_output(['git','diff','--name-only',rev,'--','scripts','learning','sim','config'])
assert rt.sha(repo/'scripts/mm10/vision10.py')=='12142224cc9d15ac4088e6870f4e4c9a97fc563e7e360a5523ef6dd12493910d'
lock=rt.read(rt.OLD9/'lock.json')
def model(root,side,goal):
    assert root==rt.OLD9 and side in ['push','pull']
    path=root/f'B/native-models/{side}.mjb'
    assert rt.sha(path)==lock['models'][side]
    return mj.MjModel.from_binary_path(str(path))
worldsrc.prepare_plant=model
def oracle_only(self,o):
    # Oracle replacement in original Feedback.control uses the 10 Hz freshness signal, disregards vision output.
    self.fresh=self.stamp!=o['image_t']
    if self.fresh:self.stamp=o['image_t']
    return None,False
def arm_interp(w,control):
    original=mj.mj_step;mp=w.writer.mapping;ids=mp.actuator_ids[16:22]
    prev=None;step=0
    def execute(m,d,*a,**kw):
        nonlocal prev,step
        if d is w.d:
            sub=step%10; step+=1
            bias=(d.qfrc_bias[mp.dof]*mp.bias_gain)[16:22]
            raw=d.ctrl[ids]-bias
            if control[0] and prev is not None and sub<9:
                d.ctrl[ids]=prev+(raw-prev)*((sub+1)/10.)+bias
            if sub==9:prev=raw.copy()
        return original(m,d,*a,**kw)
    return patch.object(mj,'mj_step',execute)
def do(i,variant):
    t0=time.monotonic();g={'S':'strict','V':'servo','T':'template'}
    left,right=map(g.get,variant[:2]);name=f'truth-b1-{left}-{i:03}'
    j=rt.read(rt.path(name)/'job.json');old=rt.row(name)
    assert j['oracle'] and j['split']=='engineering' and j['i']==i and j['group']==left and j['code']==rt.source()
    with np.load(rt.locked(name,'motion.npz'),allow_pickle=False) as a:
        tr0=a['trace'];q0=a['qpos'];f0=a['wave']
    draw=plant.scene(j);w=n.World(rt.OLD9,draw);n.enable(w,.003);n.clock_only(w)
    assert w.m.opt.timestep==.002 and w.m.nu==23
    nav=vn.Feedback(w,j)
    nav.estimate=oracle_only.__get__(nav)
    paid=Counter();waves=[];tmap=[];first=None;arm=None;limit=[False];change=None
    old_meter=w.j.observe
    def measured(*args,**kwargs):
        v=old_meter(*args,**kwargs);z=w.j.last
        waves.append([z['net_door_n'],z['tcp_handle_m'],z['station_error_m'],z['hinge_deg'],int(z['both']),z['jaw_m']])
        return v
    w.j.observe=measured
    def firstdiff(x,y):
        nn=min(len(x),len(y));ii=np.flatnonzero((x[:nn]!=y[:nn]).any(-1))
        return int(ii[0]) if len(ii) else (None if len(x)==len(y) else nn)
    try:
        o=w.observe()
        with arm_interp(w,limit):
            while not o['done']:
                assert paid['paid']<j['bound']
                ph=int(nav.phases[min(nav.obs.cursor,len(nav.phases)-1)])
                # The phase below is the pre-recorded command template's cursor, not the episode adjudicator.
                if nav.obs.armed and ph>=4 and change is None:change=w.tick
                if change is not None:
                    nav.group=left if variant.endswith('A') and ph>=8 else right
                    if variant.endswith('I'):limit[0]=True
                if left=='template' and variant=='TTfix':nav.obs.ticks+=1
                cmd,e,ok=nav.control(o)
                if nav.obs.armed and arm is None:arm=w.tick
                tmap.append(ph)
                o=n.record_step(w,o,np.clip(cmd,-n.SCALE,n.SCALE),'student',paid)
        f=np.array(waves);data=w.writer.arrays
        q=np.asarray(data['qpos']);cmd=np.asarray(data['high9_requested'])
        dq=firstdiff(q,q0);df=firstdiff(f[:,:4],f0);dc=firstdiff(cmd,tr0[:,-9:].astype('f'))
        hold=0 if change is None else int(change*10)
        phases=w.j.events
        r=dict(i=i,variant=variant,task=old['task'],events=int(w.j.i),full=bool(w.j.passed),failure=(w.j.failure or {}).get('reason'),
               old_events=old['events'],old_failure=old['failure'],old_steps=old['steps'],steps=paid['steps'],decisions=paid['paid'],
               arm_tick=arm,switch_tick=change,different_q_tick=dq,different_f_step=df,different_cmd_tick=dc,
               pre_match=(df is None or (change is not None and df>=hold)) and (dq is None or dq>=change+1 if change is not None else dq is None) and (dc is None or dc>=change if change is not None else dc is None),
               peak=float(f[:,0].max()),peak_after=float(f[hold:,0].max()) if change is not None else None,
               end_force=float(f[-1,0]),end_tcp_mm=float(1e3*f[-1,1]),end_xy_mm=float(1e3*f[-1,2]),max_angle=float(f[:,3].max()),
               above6ms=2*int((f[:,0]>6).sum()),both_ms=2*int(f[:,4].sum()),station_max_after_mm=float(f[hold:,2].max()*1e3) if change is not None else None,
               wave_sha=hashlib.sha256(f[:,:4].tobytes()).hexdigest(),base_wave_sha=hashlib.sha256(f0.tobytes()).hexdigest(),
               parent=old['files']['motion.npz'],actor='oracle_geometry+offline_template',scene=old['draw'],rv=rev,elapsed=round(time.monotonic()-t0,2),
               control_source='template+oracle',events_log=phases)
        print(json.dumps(r,ensure_ascii=True,allow_nan=False,default=lambda x:x.item()),flush=True)
    finally:
        w.close();nav.close()
if __name__=='__main__':
    for pair in sys.argv[1:]:
        index,group=pair.split(':')
        do(int(index),group); gc.collect()

