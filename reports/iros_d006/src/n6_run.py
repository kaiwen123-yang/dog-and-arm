"""D006 one-source CPU native worker. Original 2 ms judge and 20 ms actuator ABI.

Full starts create a new physical world per candidate. Search branches share
one immutable pregrasp state, then run in bounded independent fork processes.
No copies or writable links to a previous run. All writes are below G.
"""
from collections import deque
from pathlib import Path
from unittest.mock import patch
import os
import re
import sys
import time
import traceback

import numpy as np
from n6_source import G,F,STAMP,read,sha,source,configure,provenance,st
import native5_run as base
import native5_resume as resume
from posture_control import Body
import act6


def prefix_check(a,b,limit=False):
    if b is None:
        return dict(prefix_equal=None,first_diff=None)
    n=min(len(a['applied']),len(b['applied']))
    delta=a['applied'][:n]!=b['applied'][:n]
    # The solver consumes clipped float64 local commands before logging them
    # in float32. For old D002 K the undeformed local request is the reference
    # up to the very first change in any channel.
    local=a['low'][:n,30:46].clip(-1.,1.)
    old=(b['low'][:n,30:46] if 'low' in b else a['low'][:n,14:30]).clip(-1.,1.)
    legs=(local[:,:12]!=old[:,:12]).any(1)
    wheels=(local[:,12:]!=old[:,12:]).any(1)
    first=base.first
    change=first(delta.any(1)|legs|wheels)
    if limit: assert change is None and n==len(a['applied'])
    k=n if change is None else change
    for field,end in [('qpos',k+1),('qvel',k+1),('signals',10*k),
                      ('sensor',min(n,k+1)),('applied',k)]:
        assert np.array_equal(a[field][:end],b[field][:end]),(field,k)
    count=min(len(a['image_sha']),len(b['image_sha']),k//5+1)
    for field in ('image_sha','exposure'):
        assert np.array_equal(a[field][:count],b[field][:count]),(field,k)
    return dict(prefix_equal=True,prefix_decisions=k,first_diff=change,
        first_arm=first(delta[:,2:8].any(1)),first_base=first(delta[:,:2].any(1)),
        first_jaw=first(delta[:,8]),first_leg=first(legs),first_wheel=first(wheels),
        changed_applied=change is not None,common_frames=count,
        first_state=first((a['qpos'][:n+1]!=b['qpos'][:n+1]).any(1)))


class Run(base.Run):
    def progress(self,tag):
        dest=self.home if tag=='prefix' else self.home/tag
        j=self.w.j
        row=dict(at=st.now(),candidate=tag,pid=os.getpid(),steps=j.steps,events=j.i,
                 physics_steps=j.steps-self.origin,training_updates=0,decisions=self.w.tick)
        st.put(dest/'progress.json',row)
        if getattr(self,'full',False):
            st.put(self.home/'progress.json',dict(row,physics_steps=self.paid+row['physics_steps']))

    def step(self,tag):
        super().step(tag)
        self.roll_history.append(self.body.roll)

    def trace(self,d,origin):
        self.hist['roll']=self.roll_history
        # A D005 prefix can have fewer diagnostic columns. Its original bytes
        # stay in the old trace. Right-pad only the in-memory assembly at hand.
        if origin:
            i=origin//10
            h=self.hist['aux']
            width=len(h[i])
            if len(h[0])!=width:
                h[:i]=list(np.pad(np.asarray(h[:i]),((0,0),(0,max(0,width-len(h[0])))))[:,:width])
        return super().trace(d,origin)

    def score(self,a):
        row=super().score(a)
        e=self.entry
        e2=row['event_log'][1]['end_step'] if row['events']>=2 else None
        row.update(clean_full=bool(row['full'] and not row['early']),
                   early_ms=2*(e2-10*e['tick']) if row['early'] and e2 is not None else 0,
                   roll_peak_rad=float(abs(a['roll']).max()),
                   height_peak_m=float(abs(a['low'][:,0]).max()),pitch_peak_rad=float(abs(a['low'][:,1]).max()),
                   loaded_unsupported=int((np.isin(a['signals'][:,0],[4,5]) & (a['signals'][:,17]==0)).sum()))
        return row


def new_run(home,meta,old,initial,full=False):
    run=Run(home,meta,old,initial)
    run.full=full
    run.roll_history=[]
    return run


def restore(run,root,block):
    assert block['state']==sha(root/'state.pkl.zst') and block['trace']==sha(root/'trace.npz')
    resume.restore(run,root,block)
    run.roll_history=[0.]*block['tick']
    assert not np.any(run.hist['low'] and np.asarray(run.hist['low'])[:,2:14])
    assert not run.m.interp[0] and not run.shadow.interp[0]


def child(run,path,item,spec,origin):
    sys.stdout.flush()
    pid=os.fork()
    if pid==0:
        try:
            run.m.configure(base.cfg(item))
            run.shadow.configure(base.cfg(item))
            run.run(path,item,spec,origin,0)
        except BaseException:
            error=traceback.format_exc()
            st.put(path/'error.json',dict(at=st.now(),pid=os.getpid(),error=error))
            print(error,file=sys.stderr,flush=True)
            os._exit(1)
        os._exit(0)
    return pid


def settled(path,item,origin):
    row=read(path/'result.json')
    assert row['trace']==sha(path/'trace.npz') and row['id']==item['id']
    assert row['cfg']==base.cfg(item) and row['origin']==origin and row['physics_steps']==row['steps']-origin
    return row


def parallel(run,spec,paths,origin,paid,done):
    waiting=deque(paths)
    active={}
    failures=[]
    last=0.
    width=int(spec.get('workers',1))
    assert 1<=width<=6
    while waiting or active:
        while waiting and len(active)<width and not failures:
            item=waiting.popleft()
            path=run.home/item['id']
            path.mkdir()
            pid=child(run,path,item,spec,origin)
            active[pid]=item
            st.put(path/'start.json',dict(pid=pid,at=st.now(),origin=origin))
        for pid,item in list(active.items()):
            exited,status=os.waitpid(pid,os.WNOHANG)
            if not exited: continue
            del active[pid]
            if status:
                failures.append((item['id'],pid,status))
            else:
                try: done[item['id']]=settled(run.home/item['id'],item,origin)
                except Exception: failures.append((item['id'],pid,traceback.format_exc()))
        if time.monotonic()-last>=1. or not active:
            last=time.monotonic()
            detail={}
            for pid,item in active.items():
                p=run.home/item['id']/'progress.json'
                detail[item['id']]=read(p) if p.is_file() else dict(pid=pid,physics_steps=0)
            steps=paid+sum(r['physics_steps'] for r in done.values())+sum(r['physics_steps'] for r in detail.values())
            st.put(run.home/'progress.json',dict(at=st.now(),pid=os.getpid(),children=detail,
                   candidate=next(iter(detail),None),completed=list(done),physics_steps=steps,training_updates=0))
        if failures and not active: raise RuntimeError(failures)
        if active: time.sleep(.1)


@st.torch.no_grad()
def main(name,home):
    assert home==G/'jobs'/name and home.resolve()==home and not (home/'result.json').exists()
    issue=read(home/'issued.json')
    assert issue['spec_sha']==sha(home/'spec.json') and issue['decision_sha']==STAMP
    spec=read(home/'spec.json')
    meta,old=source(spec['source'])
    st.seal(home/'native_plan.json',meta)
    items=spec['candidates']
    assert len(items)==len({x['id'] for x in items})>0
    assert all(re.fullmatch(r'[A-Za-z0-9_-]+',x['id']) and x['id']!='prefix' for x in items)
    fork=spec['mode']=='fork'
    assert fork or (spec['mode']=='full' and not spec.get('prefix_from'))
    shared=None
    origin=paid=0
    prefix=None
    run=None
    done={}
    try:
        if fork:
            run=new_run(home,meta,old,{})
            prefix=home/'prefix'
            if spec.get('prefix_from'):
                prefix,shared=provenance(spec,meta)
                st.seal(home/'prefix.json',dict(path=str(prefix),source=spec['prefix_from'],
                        trace=shared['trace'],state=shared['state'],steps=shared['steps']))
                restore(run,prefix,shared)
            elif (prefix/'result.json').is_file():
                assert prefix.resolve()==prefix
                shared=read(prefix/'result.json')
                assert shared['meta']==meta
                restore(run,prefix,shared)
                paid=shared['steps']
            else:
                prefix.mkdir()
                with st.arm_interp(run.w,run.m.interp):
                    shared=run.prefix(prefix,spec)
                paid=shared['steps']
            origin=shared['steps']
        todo=[]
        for item in items:
            d=home/item['id']
            if d.exists():
                assert d.resolve()==d and (d/'result.json').is_file(),('unresolved candidate',d)
                done[item['id']]=settled(d,item,origin)
            else:todo.append(item)
        if fork:
            with st.arm_interp(run.w,run.m.interp):
                parallel(run,spec,todo,origin,paid,done)
        else:
            for item in todo:
                path=home/item['id']
                path.mkdir()
                run=new_run(home,meta,old,base.cfg(item),True)
                with st.arm_interp(run.w,run.m.interp):
                    run.run(path,item,spec,0,sum(r['physics_steps'] for r in done.values()))
                done[item['id']]=settled(path,item,0)
                run.close()
                run=None
    finally:
        if run:run.close()
    rows=[done[item['id']] for item in items]
    st.put(home/'result.json',dict(key=name,meta=meta,source=spec['source'],rows=rows,
        physics_steps=paid+sum(r['physics_steps'] for r in rows),training_updates=0,
        shared_steps=paid,reused_steps=origin-paid,shared=shared,mode=spec['mode'],
        prefix_from=spec.get('prefix_from'),prefix_origin=str(prefix) if prefix else None,
        spec_sha=sha(home/'spec.json'),decision_sha=STAMP,at=st.now()))


def execute(name,home):
    with patch.object(base,'configure',configure),patch.object(base,'Body',Body), \
         patch.object(base,'ctrl5',act6),patch.object(base,'check_prefix',prefix_check), \
         patch.object(resume,'check_prefix',prefix_check):
        main(name,home)


if __name__=='__main__':
    execute(sys.argv[1],Path(sys.argv[2]).resolve())
