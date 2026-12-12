"""D003 recovery panel only. Read-only independent checks, no simulator imports."""
import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
import numpy as np

DECISION='2841f9df2e027507e1732bb9c91834ad15d58887f24bfaf24b6213d1413ef436'
TASKS=('pull15','pull25','push15','push25')
CONDITIONS=('clean','original','alternate')
MODES=('hold','recover')
TIMES={'pull':(None,245,230),'push':(None,300,310)}
PHASES=('approach_base','settle','reach_handle','grasp','open','hold','release',
        'retreat_arm','post_release_hold','stow','retreat_base','final')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(s):
    v=[s['side'],s['goal'],s['perturbation']]
    return hashlib.sha256(json.dumps(v,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def physical(s):
    return (s['side'],s['goal'],*[s['perturbation'][k] for k in ('dx','dy','yaw')])


def unpack(plan):
    ss=plan.get('scenes',plan.get('native',{}).get('draws',[]))
    return ss.values() if isinstance(ss,dict) else ss


def roots(W,V,T,scenes,d1,d2):
    here=set(map(physical,scenes.values()))
    assert len(here)==len({s['id'] for s in scenes.values()})==len(scenes)==8
    assert Counter(s['side']+str(s['goal']) for s in scenes.values())=={task:2 for task in TASKS}
    old=set()
    for name in d1['lanes']:
        old.update(map(physical,unpack(read(T/name/'plan.json'))))
    prior=set()
    for lane,rows in d2['splits']['roots'].items():
        v={tuple(q) for q in rows}
        assert v==set(map(physical,unpack(read(V/lane/'plan.json')))),lane
        prior.update(v)
    assert len(prior)==20 and here.isdisjoint(prior) and here.isdisjoint(old)
    history=set()
    for path in [*(T.parent/'mm09-20261210/splits'/(k+'.json') for k in ('train','engineering','dev','diagnostic')),
                 T.parent/'mm08-20261210/splits/train.json',
                 T.parent/'iros-door-transfer-20261212-01a2680e/scenes.json']:
        history.update(map(physical,read(path)))
    assert here.isdisjoint(history)
    siblings={}
    for p in sorted([*W.glob('*/scenes.json'),*W.glob('*/plan.json')]):
        if p.parent.name=='recovery':
            continue
        others=unpack(read(p) if p.name=='plan.json' else {'scenes':read(p)})
        block={physical(s) for s in others if isinstance(s,dict) and 'perturbation' in s}
        assert block.isdisjoint(here),p
        if block:
            siblings[p.parent.name]=len(block)
    return dict(independent_roots=len(here),roots={k:fingerprint(s) for k,s in scenes.items()},
                D001_reserved=len(old),D002=len(prior),prior_splits=len(history),siblings=siblings,
                definition='side, goal, dx, dy, yaw. Conditions and branches share parents.')


def verify_plan(W,V,T,folder,plan):
    decision=W/'src/D003.json'
    assert sha(decision)==DECISION
    d=read(decision)
    assert d['decision_id']=='IROS-D003' and d['experiment']['D']['new_attempts']==48
    assert sha(V/'verified.json')==d['evidence']['sha256']
    d2=read(V/'verified.json')
    assert d2['base']==sha(T/'verified.json')
    d1=read(T/'verified.json')
    for f in ('recovery_logic.py','recovery_rz.py','recovery_smooth.py','clear_view.py',
              'endpose.py','tracking.py','arc.py','regular.py','joint.py'):
        assert sha(V/'src'/f)==d2['sources'][f],f
    for f in ('sup_core.py','handoff_supervisor.py','geo_rz.py','depth_pose.py','phase_fit.py'):
        assert sha(T/'src'/f)==d1['files'][f],f
    for f,digest in plan.get('files',{}).items():
        locations=[root/'src'/f for root in (W,V,T)]
        assert any(p.is_file() and sha(p)==digest for p in locations),f
    assert plan.get('source',d['source_commit'])==d['source_commit']
    assert plan.get('decision_sha',DECISION)==DECISION
    assert plan.get('friction',{'mid':1.6})['mid']==1.6
    ss=plan['scenes']
    if (folder/'scenes.json').exists():
        assert ss==read(folder/'scenes.json')
    checked=roots(W,V,T,ss,d1,d2)
    by_root={k:{} for k in ss}
    assert len(plan['jobs'])==48
    for name,j in plan['jobs'].items():
        assert Path(name).name==name and j['load']=='mid'
        side=ss[j['scene']]['side']
        idx=(j['condition'],j['mode'])
        assert idx[0] in CONDITIONS and idx[1] in MODES
        assert j['fault']==TIMES[side][CONDITIONS.index(idx[0])],(name,j['fault'])
        assert j['pull']==[3.35,5.9,2.35] and j['push']==[3.65,8.4,5.5]
        assert idx not in by_root[j['scene']]
        by_root[j['scene']][idx]=name
    assert all(len(v)==6 for v in by_root.values())
    return by_root,checked


def first(mask):
    where=np.flatnonzero(mask)
    return int(where[0]) if len(where) else None


def same(x,y,label):
    if not np.array_equal(x,y):
        raise ValueError(f'Paired prefix mismatch {label}: {x.shape}, {y.shape}')


def camera(a,r):
    obs,x,h,frames,digests=(a[k] for k in ('sensor','control','aux','exposure','image_sha'))
    ticks=np.arange(len(x))
    times=ticks*.02
    stamps=(ticks//5)*.10
    assert np.allclose(obs[:,-2],times.astype(obs.dtype),rtol=0,atol=1e-7)
    assert np.allclose(obs[:,-1],stamps.astype(obs.dtype),rtol=0,atol=1e-7)
    assert len(frames)==r['frames']==len(digests)==(len(x)+4)//5
    same(frames[:,0],ticks[::5],'camera cadence')
    same(h[:,5],ticks%5==0,'input flag')
    assert np.all((frames[:,2]>=0)&(frames[:,2]<=5))
    assert np.all((frames[:,4]>=0)&(frames[:,4]<=1))
    assert all(re.fullmatch(b'[a-f0-9]{64}',v) for v in digests)
    assert np.all(h[:,6]<=h[:,5]) and np.all(h[:,7]<=h[:,6])
    return dict(frames=len(frames),last_exposure_tick=int(frames[-1,0]),
                last_decision_tick=int(ticks[-1]),last_age_ms=int((len(x)-1)%5)*20,
                terminal_step=r['steps'],depth_fits=int(h[:,6].sum()),
                verified_image_sequence_sha256=hashlib.sha256(digests.tobytes()).hexdigest())


def physics(sig,r,goal):
    n=len(sig)
    # A rise at the next substep confirms that the current stage completed.
    cuts=np.flatnonzero(np.diff(sig[:,0]))+1
    stages=sig[np.r_[0,cuts],0]
    same(stages,np.arange(len(stages)),'event order')
    assert len(stages)<=12 and bool(r['failure'])==bool(r['first_failure'])
    ends=cuts.tolist()
    if r['failure'] is None:
        assert len(stages)==12
        ends.append(n)
    else:
        v=r['first_failure']
        assert v['step']==n and v['reason']==r['failure'] and v['phase']==PHASES[len(ends)]
        assert abs(v['tcp_handle_m']-sig[-1,2])<1e-9 and abs(v['net_door_n']-sig[-1,1])<1e-8
    assert len(ends)==r['events']==len(r['event_log']) and r['full']==(len(ends)==12)
    for j,(stop,event) in enumerate(zip(ends,r['event_log'])):
        assert stop==event['end_step'] and event['phase']==PHASES[j]
        assert abs(event['time_s']-stop*.002)<1e-7
        assert abs(event['net_door_n']-sig[stop-1,1])<1e-8 and abs(event['tcp_handle_m']-sig[stop-1,2])<1e-9
    # Re-evaluate the observable parts of the unmodified 500 Hz events.
    for stage,count in [(2,30),(3,100),(4,75),(5,250),(6,75)]:
        if len(ends)<=stage:
            break
        last=ends[stage]
        v=sig[last-count:last]
        assert len(v)==count and np.all(v[:,0]==stage)
        if stage in (2,3,5):
            assert np.all(v[:,2]<=.005) and np.all(v[:,4]<=.020) and np.all(v[:,5]<=2.)
        if stage in (3,4,5):
            assert np.all(v[:,6]==1)
        if stage in (3,5):
            assert np.all((v[:,7]>=.012)&(v[:,7]<=.035))
        if stage in (4,5):
            assert np.all(abs(v[:,3]-goal)<=2.)
        if stage==5:
            assert np.all(v[:,17]==1) and np.all(abs(v[:,13])<.01)
        if stage==6:
            assert np.all(v[:,18]<=.01)
    assert np.allclose(np.linalg.norm(sig[:,8:11],axis=1),sig[:,2],rtol=1e-6,atol=1e-8)
    assert np.allclose(np.linalg.norm(sig[:,14:17],axis=1),sig[:,1],rtol=1e-6,atol=1e-8)
    assert abs(float(np.max(sig[:,1]))-r['peak'])<1e-8
    load=sig[(sig[:,0]==4)|(sig[:,0]==5)]
    metrics=dict(peak_N=float(sig[:,1].max()),peak_step=int(np.argmax(sig[:,1]))+1,
                 over6_substeps=int(np.sum(sig[:,1]>6.)),unsupported_substeps=int(np.sum(sig[:,17]==0)),
                 loaded_substeps=len(load),loaded_flags=[])
    if len(load):
        flags={'force':load[:,1]>6.,'TCP':load[:,2]>.005,'zone':(load[:,4]>.020)|(load[:,5]>2.)}
        for name,bad in flags.items():
            if bad.any():
                assert len(ends) in (4,5) and not bad[:-1].any()
                metrics['loaded_flags'].append(name)
        if r['failure']=='grip_base_handle_or_load_limit':
            assert metrics['loaded_flags']
        metrics.update(loaded_peak_N=float(load[:,1].max()),max_tcp_mm=float(1000*load[:,2].max()),
            load_end_tangent_radial_z_mm=(load[-1,8:11]*1000).tolist(),
            load_peak_abs_tangent_radial_z_mm=(np.max(abs(load[:,8:11]),axis=0)*1000).tolist(),
            loaded_no_support=int(np.sum(load[:,17]==0)),loaded_not_both=int(np.sum(load[:,6]==0)))
    return ends,metrics


def recovery(a,r,ends):
    h,x,f,u,obs=(a[k] for k in ('aux','control','signals','applied','sensor'))
    d=r['detail']
    permit=first(x[:,7])
    trigger=first(x[:,6])
    pulse=first(h[:,2])
    locked=first(h[:,4])
    clear=first(h[:,19])
    move=first(h[:,3]==6)
    measured=first(h[:,3]==2)
    retry=first(h[:,20])
    accepted=first((np.arange(len(x))>trigger)&(x[:,6]==0)) if trigger is not None else None
    markers=dict(permit=permit,trigger=trigger,injected=pulse,start_return=move,cleared=clear,
                 remeasured=measured,accepted=accepted,retry=retry)
    for k,t in markers.items():
        assert t==d[k],(r['key'],k,t,d[k])
    assert d['locked']==(locked is not None)
    assert permit==(r['entry'] or {}).get('tick')
    early=bool(permit is not None and (len(ends)<2 or 10*permit<ends[1]))
    assert early==bool(r['entry'] and r['entry']['early'])
    assert np.count_nonzero(h[:,2])==int(pulse is not None)
    if pulse is not None:
        assert pulse==permit+r['job']['fault']==trigger and x[pulse,3]==2
    grip=ends[3] if len(ends)>=4 else None
    grabbed=bool(retry is not None and grip is not None and grip>retry*10)
    result=dict(**markers,early=early,permit_minus_E2_ms=20*permit-2*ends[1]
                if permit is not None and len(ends)>=2 else None,
                unlock_refused=bool(trigger is not None and retry is None and d['mode']=='recover'),
                locked=d['locked'],locked_at=locked,lock_reason=d['lock_reason'],
                after_retry_E4=grabbed,after_retry_E4_step=grip if grabbed else None,
                recovered_E12=bool(grabbed and r['full']),triggered_E12=bool(trigger is not None and r['full']))
    if trigger is None:
        assert not d['locked'] and all(markers[k] is None for k in markers if k!='permit')
        return result
    assert trigger>0 and permit is not None and permit<trigger
    if d['mode']=='hold':
        assert move is None and clear is None and retry is None and locked==trigger
    last=retry if retry is not None else len(u)
    assert np.array_equal(u[trigger],np.r_[0.,0.,u[trigger-1,2:]])
    assert np.all(u[trigger:last,:2]==0.) and np.all(u[trigger:last,8]==u[trigger-1,8])
    delta=np.max(abs(np.diff(u[trigger-1:last,2:8],axis=0)),axis=1)
    assert np.max(delta)<=.0250001
    moving=np.flatnonzero(delta>0)+trigger
    if len(moving):
        assert move is not None and trigger<move<=moving[0]<=moving[-1]<trigger+100
        assert np.all(h[moving,13]==1) and np.all(h[moving,14]==1) and not np.any(h[moving,15])
        for t in moving:
            prior=h[t-10:t+1]
            assert len(prior)==11 and np.all(prior[:,29]==1)
            assert np.all(prior[:,9]>.055) and np.all(prior[:,10]>.070) and np.all(prior[:,12]>.070)
            assert np.all(abs(prior[:,10]-prior[:,12])<.004) and np.all(abs(prior[:,11])<.01)
            assert np.all(prior[:,8]<.040) and prior[:,5].sum()>=2
    if locked is not None:
        assert np.all(u[locked:,2:]==u[locked-1,2:]) and np.all(u[locked:,:2]==0.)
    active=f[trigger*10:last*10]
    result.update(arm_change_ticks=len(moving),contact_before_trigger=bool(np.any(f[:10*trigger,18]>.01)),
                  trigger_template_phase=int(x[trigger,3]),trigger_judge_phase=int(x[trigger,1]),
                  window_contact_substeps=int(np.sum(active[:,18]>.01)),
                  window_no_support_substeps=int(np.sum(active[:,17]==0)),
                  window_bilateral_substeps=int(np.sum(active[:,6]>0)),
                  window_peak_N=float(np.max(active[:,1])),window_substeps=len(active),
                  trigger_tcp_mm=float(1000*f[trigger*10,2]),trigger_est_tcp_mm=float(1000*h[trigger,9]))
    if clear is not None:
        assert move is not None and trigger<move<clear<trigger+100
        assert h[clear,7]==h[clear,5]==h[clear,13]==h[clear,14]==1
        assert h[clear,9]>max(.100,h[trigger,9]+.005)
        assert np.max(abs(obs[clear,39:45]))<.05
        result.update(clear_delay_ticks=clear-trigger,clear_true_mm=float(f[clear*10,2]*1000),
                      clear_est_mm=float(h[clear,9]*1000),clear_truth_gain_mm=float(
                      (f[clear*10,2]-f[trigger*10,2])*1000))
    if measured is not None:
        assert clear is not None and measured-clear>=11
        assert np.sum(h[clear+1:measured+1,7])>=3 and h[measured,7]==1
    if accepted is not None:
        assert measured is not None and accepted-measured>=51
        assert d['recheck_frames']>=3 and d['verify_frames']>=11
        fresh=np.flatnonzero(h[measured+1:accepted+1,5])+measured+1
        assert len(fresh)>=11 and fresh[-1]==accepted and np.all(h[fresh[-11:],7]==1)
        assert np.all(np.diff(fresh[-11:])==5)
        z=slice(accepted-50,accepted+1)
        assert np.all(abs(h[z,27])<.005) and np.all(abs(h[z,28])<np.deg2rad(.5))
        assert np.all(np.linalg.norm(x[z,8:10],axis=1)<.006)
        assert np.all(abs(np.arctan2(x[z,10],x[z,11]))<np.deg2rad(.65))
        result.update(recheck_valid_frames=int(np.sum(h[clear+1:measured+1,7])),
                      verify_valid_frames=int(np.sum(h[fresh,7])),reauthorize_ticks=accepted-trigger)
    if retry is not None:
        assert accepted is not None and retry==accepted+1
        assert max(abs(u[retry,2:8]-u[retry-1,2:8]))<=.0250001 and u[retry,8]>=u[retry-1,8]
        assert h[retry,13]==h[retry,14]==1 and not h[retry,15]
        result['retry_delay_ticks']=retry-trigger
    return result



def inspect_one(folder,plan,key,digest):
    p=folder/key; r=read(p/'result.json'); j=plan['jobs'][key]; issued=read(p/'issued.json')
    assert issued['plan']==r['plan']==digest and issued['key']==r['key']==key
    assert r['job']==j and r['oracle'] is False and sha(p/'trace.npz')==r['trace']
    scene=plan['scenes'][j['scene']]
    assert r['root']==fingerprint(scene) and r['task']==scene['side']+str(scene['goal'])
    assert j['controller']==j['mode']==r['detail']['mode'] and j['module']=='line_d'
    assert r['detail']['fault']==j['fault']
    with np.load(p/'trace.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    assert all(np.isfinite(v).all() for k,v in a.items() if k!='image_sha')
    u,x,h,s,obs=(a[k] for k in ('applied','control','aux','signals','sensor'))
    n=len(u)
    assert n==r['decisions']==r['hidden_invariance']==len(x)==len(h)==len(obs)
    assert len(a['qpos'])==len(a['qvel'])==n+1
    assert len(s)==r['steps'] and 10*(n-1)<len(s)<=10*n
    assert s.shape[1]==26 and x.shape[1]==30 and h.shape[1]==len(plan['fields'])==31
    same(x[:,0],np.arange(n),'clock')
    same(x[:,0],h[:,0],'supervisor')
    same(s[::10,0],x[:,1],'judge')
    same(u,x[:,-9:].astype(u.dtype),'applied')
    same(obs[1:,68:75],u[:-1,2:],'prior')
    ends,metrics=physics(s,r,scene['goal'])
    result=recovery(a,r,ends)
    result.update(key=key,scene=j['scene'],task=r['task'],root=r['root'],
                  condition=j['condition'],mode=j['mode'],fault=j['fault'],
                  steps=r['steps'],decisions=n,events=len(ends),event_steps=ends,
                  full=r['full'],failure=r['failure'],first_failure=r['first_failure'],
                  receipt=sha(p/'result.json'),trace=r['trace'],camera=camera(a,r),physics=metrics)
    return result,a


def prefix(a,b,t,label):
    for name,n in [('qpos',t+1),('qvel',t+1),('applied',t),('signals',t*10),
                   ('sensor',t+1),('exposure',t//5+1),('image_sha',t//5+1)]:
        same(a[name][:n],b[name][:n],label+' '+name)


def paired(hold,recover,clean):
    left,a=hold;right,b=recover;t=left['trigger']
    for k in ('root','scene','condition','fault','permit','early','injected','trigger'):
        assert left[k]==right[k],k
    n=min(len(a['control']),len(b['control']))
    changed=first(np.any(a['applied'][:n]!=b['applied'][:n],axis=1))
    if t is None:
        assert changed is None and left['steps']==right['steps']
        for k in a:same(a[k],b[k],'untouched pair '+k)
        count=n
    else:
        assert changed is None or changed>t
        count=changed if changed is not None else n-1
        prefix(a,b,count,'hold/recover')
        same(a['control'][:t+1],b['control'][:t+1],'same hold')
        same(a['aux'][:t],b['aux'][:t],'supervisor')
    if clean is not None:
        q,c=clean
        assert left['root']==q['root'] and left['permit']==q['permit']
        if left['injected'] is not None:
            p=left['injected']
            prefix(a,c,p,'fault/no-fault')
            same(a['control'][:p],c['control'][:p],'before pulse')
            same(a['aux'][:p],c['aux'][:p],'before pulse')
            delta=a['control'][p,8:15]-c['control'][p,8:15]
            assert np.allclose(delta,[.022,0.,0.,0.,0.,0.,0.],atol=1.e-7,rtol=0.)
    return dict(scene=left['scene'],root=left['root'],condition=left['condition'],
                task=left['task'],hold=left['key'],recover=right['key'],
                trigger=t,injected=left['injected'],matched_prefix_decisions=count,
                first_applied_difference=changed,hold_E12=left['full'],recover_E12=right['full'],
                rescued=int(not left['full'] and right['full']),degraded=int(left['full'] and not right['full']),
                recovered_E12=right['recovered_E12'],
                clean_E12=clean[0]['full'] if clean is not None else None)


def summarize(rows):
    t=[v for v in rows if v['trigger'] is not None]
    stages=('permit','injected','trigger','start_return','cleared','remeasured','accepted','retry')
    return dict(n=len(rows),distinct_roots=len({r['root'] for r in rows}),
                no_permission=sum(r['permit'] is None for r in rows),
                no_trigger=len(rows)-len(t),triggered_denominator=len(t),
                **{key:sum(v[key] is not None for v in rows) for key in stages},
                **{key:sum(int(v[key]) for v in rows) for key in
                   ('early','locked','unlock_refused','after_retry_E4','triggered_E12','recovered_E12','full','steps','decisions')},
                **{f'E{i}':sum(r['events']>=i for r in rows) for i in (2,3,4,5,6,7,12)},
                frames=sum(r['camera']['frames'] for r in rows),
                lock_reasons=dict(Counter(v['lock_reason'] for v in rows if v['locked'])),
                failures=dict(Counter(r['failure'] for r in rows if r['failure'])),
                recovery_contact_substeps=sum(v['window_contact_substeps'] for v in t),
                recovery_no_support_substeps=sum(v['window_no_support_substeps'] for v in t))


def audit(W=None,partial=False):
    W=Path(W or os.environ['W']); V,T=Path(os.environ['V']),Path(os.environ['T'])
    folder=W/'recovery';plan=read(folder/'plan.json');digest=sha(folder/'plan.json')
    assert plan['decision_rev']=='IROS-D003' and plan['parent_joint']==sha(V/'joint/plan.json')
    assert plan['name']=='recovery' and plan['frozen']==read(V/'verified.json')['sources']
    by_root,checked=verify_plan(W,V,T,folder,plan)
    details={};pairs=[]
    for scene,index in by_root.items():
        group={}
        for (condition,mode),key in index.items():
            if partial and not (folder/key/'result.json').is_file():continue
            group[condition,mode]=inspect_one(folder,plan,key,digest)
            details[key]=group[condition,mode][0]
        for cond in CONDITIONS:
            if all((cond,m) in group for m in MODES):
                clean=group.get(('clean','hold')) if cond!='clean' else None
                pairs.append(paired(group[cond,'hold'],group[cond,'recover'],clean))
    rows=list(details.values())
    result=dict(decision_sha=DECISION,plan=digest,roots=checked,planned=48,done=len(rows),
                pair_count=len(pairs),summary=summarize(rows),
                camera_policy='Both arms 10Hz from frame zero to terminal control boundary; same SHA at matched states.',
                conditions={},pairs=pairs,details=details)
    for cond in CONDITIONS:
        here=[r for r in pairs if r['condition']==cond]
        result['conditions'][cond]=dict(
            pairs=len(here),rescued=sum(r['rescued'] for r in here),degraded=sum(r['degraded'] for r in here),
            **{m:summarize([r for r in rows if r['condition']==cond and r['mode']==m]) for m in MODES})
    result['by_task']={t:{c:summarize([v for v in rows if v['task']==t and v['condition']==c
                                              and v['mode']=='recover']) for c in CONDITIONS} for t in TASKS}
    if not partial:
        state=read(folder/'state.json')
        assert state['state']=='complete' and state['plan']==digest
        assert len(rows)==state['done']==state['denominator']==48 and len(pairs)==24
        assert set(plan['jobs'])=={p.parent.name for p in folder.glob('*/issued.json')}=={p.parent.name for p in folder.glob('*/result.json')}
        for k in ('steps','decisions','frames','full'):assert result['summary'][k]==state[k],k
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--brief',action='store_true')
    args=parser.parse_args()
    result=audit(partial=args.partial)
    if args.brief:
        for key in ('details','pairs','by_task'):result.pop(key)
    print(json.dumps(result,allow_nan=False,sort_keys=True,default=lambda x:x.item()))
