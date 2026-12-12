"""D005 native, CPU only. One scene per task. Unchanged 2 ms native judge.

Forked branches inherit the entire live MuJoCo world, pending teacher boundary,
K controller, observation history, camera clock, actuator and interpolation state.
Children never render. Trace arrays in a forked row contain only the suffix.
"""
import os
import sys
import hashlib
import traceback
import re
import pickle
from pathlib import Path
from collections import Counter
import numpy as np
from native5_source import source,configure,st,F,read,sha
from body_control import Body
import ctrl5


def cfg(item):
    return {k:v for k,v in item.items() if k!='id'}


def first(mask):
    pos=np.flatnonzero(mask)
    return int(pos[0]) if len(pos) else None


def check_prefix(a,b,limit=False):
    if b is None:
        return dict(prefix_equal=None,first_diff=None)
    n=min(len(a['applied']),len(b['applied']))
    delta=a['applied'][:n]!=b['applied'][:n]
    # A posture-only branch can diverge before a high9 request.
    if 'low' in b:
        leg=(a['low'][:n,-23:-11]!=b['low'][:n,-23:-11]).any(1)
    else:
        base=a['low'][:n,14:26].clip(-1,1).astype('f')
        leg=(a['low'][:n,-23:-11]!=base).any(1)
    change=first(delta.any(1)|leg)
    if limit: assert change is None and n==len(a['applied'])
    k=n if change is None else change
    for field,end in [('qpos',k+1),('qvel',k+1),('signals',10*k),
                      ('sensor',min(n,k+1)),('applied',k)]:
        assert np.array_equal(a[field][:end],b[field][:end]),(field,end,k)
    frames=int((a['exposure'][:,0]<=k).sum())
    for field in ('image_sha','exposure'):
        assert np.array_equal(a[field][:frames],b[field][:frames]),(field,frames)
    return dict(prefix_equal=True,prefix_decisions=k,first_diff=change,
                first_arm=first(delta[:,2:8].any(1)),first_base=first(delta[:,:2].any(1)),
                first_leg=first(leg),changed_applied=change is not None,
                first_state=first((a['qpos'][:n+1]!=b['qpos'][:n+1]).any(1)))


class Run:
    def __init__(self,home,meta,old,initial):
        self.home,self.meta,self.old=home,meta,old
        scene=meta['scene']
        w=self.w=st.n.World(st.rt.OLD9,scene)
        self.ix=configure(w,meta)
        self.body=Body(w)
        def make():
            return ctrl5.build(w,dict(side=scene['side'],goal=scene['goal']),
                               meta['params'],meta['arm'],meta['scale'],initial)
        self.m,self.shadow=make(),make()
        self.clock_only=False
        self.entry=None
        self.cost=Counter()
        self.hist={k:[] for k in ('control','sensor','exposure','image_sha','aux','signals','wheel','low')}
        self.prev=w.j.observe
        self.st=w.j.station.copy()
        self.pk=w.j.parking.copy()
        self.mp=w.writer.mapping
        w.j.observe=self.measure

    def measure(self,data,q,v,*args,**kw):
        j=self.w.j
        stage=j.i
        kw['return_wheel_slip']=True
        c=self.prev(data,q,v,*args,**kw)
        z=j.last
        er=data.site_xpos[j.tcp]-data.site_xpos[j.handle]
        h=data.site_xpos[j.handle]-data.xanchor[j.hinge.id]
        radius=np.hypot(h[0],h[1])
        rad=(er[0]*h[0]+er[1]*h[1])/radius
        tan=(-er[0]*h[1]+er[1]*h[0])/radius
        self.hist['signals'].append([stage,z['net_door_n'],z['tcp_handle_m'],z['hinge_deg'],
            z['station_error_m'],z['heading_error_deg'],z['both'],z['jaw_m'],tan,rad,er[2],
            *z['finger_n'],v[self.ix],*c.door_force,float(c.supported.all()),c.force_norm_sum,
            *data.actuator_force[self.mp.actuator_ids[16:23]]])
        self.hist['wheel'].append([*c.normal,*c.slip_long,*c.slip_lat,*c.supported,
                                  z['tilt_deg'],z['base_speed_m_s'],*data.actuator_force[self.mp.actuator_ids[:16]]])
        return c

    def progress(self,tag):
        st.put(self.home/'progress.json',dict(at=st.now(),candidate=tag,pid=os.getpid(),
               steps=self.w.j.steps,physics_steps=self.paid+self.w.j.steps-self.origin,
               training_updates=0,decisions=self.w.tick,events=self.w.j.i))

    def step(self,tag):
        m,shadow,w,H=self.m,self.shadow,self.w,self.hist
        o=w.observe()
        assert w.tick<9702 and not o['done']
        a=st.clean_input(o)
        cursor=m.nav.obs.cursor
        ph=int(m.nav.phases[cursor])
        cmd,e,ok=m.act(a)
        alt,ee,yes=shadow.act(st.clean_input(dict(o,phase=-1,oracle=None,expert=None,
                                    object=None,teacher_phase='masked',failure='masked')))
        assert np.array_equal(alt,cmd) and np.array_equal(ee,e) and ok==yes
        assert np.isfinite(cmd).all() and np.all(abs(cmd)<=st.n.SCALE+1e-7)
        assert np.array_equal(m.body_cmd,shadow.body_cmd)
        self.body.set(*m.body_cmd)
        H['aux'].append(np.asarray(m.diag(),dtype=float).copy())
        if a['image'] is not None:
            vis=st.vn.coverage(w.m,w.writer.sensors.scratch,w.job['side'],w.j.handle,*a['image'][1:])
            H['exposure'].append([w.tick,m.est.fresh,vis['verified_sample_count'],vis['center_visible'],float(a['image'][2].mean())])
            H['image_sha'].append(hashlib.sha256(b''.join(p.tobytes() for p in a['image'])).hexdigest())
        if w.tick==m.engage:
            self.entry=dict(tick=w.tick,phase=w.j.i,early=w.j.i<2)
        if not self.clock_only and m.engage is not None:
            st.n.clock_only(w)
            self.clock_only=True
        H['control'].append(np.r_[w.tick,w.j.i,cursor,ph,ok,m.est.fresh,m.hold,m.engage is not None,e[:7],st.target(o),cmd])
        H['sensor'].append(np.r_[a['p'],a['prev'],a['executor'],a['time'],a['image_t']])
        if w.tick%100==0: self.progress(tag)
        st.n.record_step(w,o,cmd,'student',self.cost)
        H['low'].append(np.r_[self.body.request,self.body.delta,self.body.nominal,self.body.raw,
                             w.writer.arrays['action_clipped'][-1]])

    def trace(self,d,origin):
        w=self.w
        j=w.j
        assert np.array_equal(j.station,self.st) and np.array_equal(j.parking,self.pk)
        assert w.m.dof_frictionloss[self.ix]==self.meta['friction'] and w.m.dof_damping[self.ix]==self.meta['damping']
        assert j.steps==len(self.hist['signals'])==self.cost['steps'] and w.tick==len(self.hist['low'])
        a={k:np.asarray(v) for k,v in self.hist.items()}
        a['image_sha']=np.asarray(self.hist['image_sha'],dtype='S64')
        writer=w.writer.arrays
        for k,n in [('applied','high9_applied'),('qpos','qpos'),('qvel','qvel')]:
            a[k]=np.asarray(writer[n])
        a['drive']=np.asarray(writer['applied_ctrl']).reshape(-1,23)[:j.steps]
        assert len(a['qpos'])==len(a['qvel'])==len(a['applied'])+1
        assert np.array_equal(a['control'][:,-9:].astype('f'),a['applied'])
        assert np.array_equal(a['sensor'][1:,52:75],a['low'][:-1,-23:])
        assert np.array_equal(a['low'][:,30:46].clip(-1,1).astype('f'),a['low'][:,-23:-7])
        assert all(np.isfinite(v).all() for k,v in a.items() if k not in ('image_sha','wheel'))
        assert np.isfinite(a['wheel'][:,np.r_[0:4,12:34]]).all()
        assert np.array_equal(a['control'][:,1],a['signals'][::10,0])
        assert origin%10==0
        suffix={}
        for key,val in a.items():
            if key in ('drive','signals','wheel'): suffix[key]=val[origin:]
            elif key in ('image_sha','exposure'): suffix[key]=val[a['exposure'][:,0]>=origin//10]
            else: suffix[key]=val[origin//10:]
        st.trace(d,**suffix)
        return a

    def prefix(self,d,spec):
        self.paid,self.origin=0,0
        m,w=self.m,self.w
        at=int(np.flatnonzero(m.nav.phases==3)[0])-int(spec.get('lead',10))
        while not w.observe()['done']:
            if 'branch_tick' in spec:
                if w.tick>=spec['branch_tick']: break
            elif m.nav.obs.cursor>=at: break
            self.step('prefix')
        assert self.clock_only and not m.interp[0] and not w.observe()['done']
        a=self.trace(d,0)
        check=check_prefix(a,self.old,True)
        assert not np.any(a['low'][:,:2])
        snap=w.snapshot()
        snap['shadow']['state']['stable_geometry']=getattr(w.teacher,'stable_geometry',0.)
        state=d/'state.pkl.zst'
        with (d/'state.pending').open('xb') as f:
            f.write(st.n.compress(pickle.dumps(snap,protocol=5)))
            f.flush();os.fsync(f.fileno())
        (d/'state.pending').replace(state)
        row=dict(meta=self.meta,steps=w.j.steps,tick=w.tick,entry=self.entry,events=w.j.i,
                 trace=sha(d/'trace.npz'),state=sha(state),**check)
        st.put(d/'result.json',row)
        return row

    def run(self,d,item,spec,origin,paid):
        self.paid,self.origin=paid,origin
        w,j=self.w,self.w.j
        self.progress(item['id'])
        while not w.observe()['done']:
            if spec.get('cutoff')=='E7' and j.i>=7: break
            if spec.get('stop_tick') is not None and w.tick>=spec['stop_tick']: break
            self.step(item['id'])
        assert j.steps>origin
        a=self.trace(d,origin)
        row=self.score(a)
        row.update(id=item['id'],cfg=cfg(item),pid=os.getpid(),trace=sha(d/'trace.npz'),
                   physics_steps=j.steps-origin,origin=origin,training_updates=0,at=st.now(),
                   mode=spec['mode'],from_zero=spec['mode']=='full',detail=self.m.report())
        st.put(d/'result.json',row)
        print(item['id'],row['events'],row['failure'],row['physics_steps'],flush=True)
        return row

    def score(self,a):
        w,j=self.w,self.w.j
        sig=a['signals']
        f=sig[:,1]
        loading=(sig[:,0]==4)|(sig[:,0]==5)
        load=sig[loading]
        wheel=a['wheel']
        slip=np.hypot(np.nan_to_num(wheel[:,4:8]),np.nan_to_num(wheel[:,8:12]))
        q=a['qpos'][:,self.mp.q[:12]]
        ids=w.m.actuator_trnid[self.mp.actuator_ids[:12],0]
        lo,hi=w.m.jnt_range[ids].T
        arm=a['qpos'][:,self.mp.q[16:22]]
        al,ah=j.ranges.T
        limb=np.minimum(q-lo,hi-q)
        flags=[]
        if j.failure:
            if j.failure['reason']=='grip_base_handle_or_load_limit':
                if f[-1]>6:flags.append('net_force')
                if sig[-1,2]>.005:flags.append('TCP')
                if sig[-1,4]>.020 or sig[-1,5]>2:flags.append('zone')
                assert flags
            else: flags.append(j.failure['reason'])
        if j.passed: assert len(load) and load[:,1].max()<=6 and load[:,2].max()<=.005
        assert j.i==len(j.events) and bool(j.passed)==(j.i==12 and not j.failure)
        base=dict(root=self.meta['root'],task=self.meta['task'],load=self.meta['load'],
                  steps=j.steps,decisions=w.tick,frames=len(a['image_sha']),events=j.i,
                  full=bool(j.passed),failure=(j.failure or {}).get('reason'),first_failure=j.failure,
                  truncated=not bool(j.passed or j.failure),event_log=j.events,entry=self.entry,
                  early=bool(self.entry and self.entry['early']),violations=flags,
                  hidden_invariance=w.tick,sw=self.m.sw,ikfail=self.m.fail,
                  peak=float(f.max()),pre_E4_peak=float(f[sig[:,0]<4].max()),
                  post_E4_peak=float(f[sig[:,0]>=4].max()) if len(load) else None,
                  loaded_peak=float(load[:,1].max()) if len(load) else None,
                  max_tcp_mm=float(load[:,2].max()*1000) if len(load) else None,
                  terminal_angle=float(sig[-1,3]),max_angle=float(sig[:,3].max()),
                  last_error_mm=(load[-1,8:11]*1000).tolist() if len(load) else None,
                  loaded_n=len(load),unsupported=int((sig[:,17]==0).sum()),
                  slip_peak=float(slip.max()),tilt_peak_deg=float(wheel[:,16].max()),
                  leg_margin=float(limb.min()),arm_margin=float(np.minimum(arm-al,ah-arm).min()),
                  leg_delta_peak=float(abs(a['low'][:,2:14]).max()),
                  low_clip_ticks=int((abs(a['low'][:,30:46])>1).any(1).sum()),
                  K_full=self.meta['K_full'],K_trace=self.meta['K_trace'])
        if len(load):
            base.update(station_peak_mm=float(load[:,4].max()*1000),heading_peak_deg=float(load[:,5].max()),
                        loaded_slip=float(slip[loading].max()),not_both=int((load[:,6]==0).sum()))
        base.update({'E'+str(n):j.i>=n for n in (4,5,6,7,12)})
        return dict(base,**check_prefix(a,self.old))

    def close(self):
        self.m.nav.close()
        self.shadow.nav.close()
        self.w.close()


def spawn(run,path,item,spec,origin,paid):
    sys.stdout.flush()
    pid=os.fork()
    if not pid:
        try:
            run.m.configure(cfg(item))
            run.shadow.configure(cfg(item))
            run.run(path,item,spec,origin,paid)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    _,status=os.waitpid(pid,0)
    if status: raise RuntimeError((item['id'],pid,status))
    return read(path/'result.json')


@st.torch.no_grad()
def main(name,home):
    assert home==F/'jobs'/name and not (home/'result.json').exists()
    spec=read(home/'spec.json')
    assert sha(home/'spec.json')==read(home/'issued.json')['spec_sha']
    meta,old=source(spec['source'])
    st.seal(home/'native_plan.json',meta)
    pairs=spec['candidates']
    assert len(pairs)==len({x['id'] for x in pairs})>0
    assert all(re.fullmatch(r'[A-Za-z0-9_-]+',x['id']) and x['id']!='prefix' for x in pairs)
    fork=spec['mode']=='fork'
    assert fork or spec['mode']=='full'
    rows=[]
    paid=0
    origin=0
    shared=None
    run=None
    try:
        if fork:
            run=Run(home,meta,old,{})
            d=home/'prefix'
            d.mkdir()
            with st.arm_interp(run.w,run.m.interp):
                shared=run.prefix(d,spec)
                paid=origin=shared['steps']
                for item in pairs:
                    path=home/item['id']
                    path.mkdir()
                    row=spawn(run,path,item,spec,origin,paid)
                    rows.append(row)
                    paid+=row['physics_steps']
        else:
            for item in pairs:
                run=Run(home,meta,old,cfg(item))
                path=home/item['id']
                path.mkdir()
                with st.arm_interp(run.w,run.m.interp):
                    row=run.run(path,item,spec,0,paid)
                rows.append(row)
                paid+=row['physics_steps']
                run.close()
                run=None
    finally:
        if run: run.close()
    st.put(home/'result.json',dict(key=name,meta=meta,source=spec['source'],rows=rows,
           physics_steps=paid,training_updates=0,shared_steps=origin,mode=spec['mode'],
           shared=shared,spec_sha=sha(home/'spec.json'),at=st.now()))


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]).resolve())
