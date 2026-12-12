"""D003-E: read-only replay of permission timing and causal diagnostics.

After stage_env.sh: python -B "$W/src/e_audit.py" recovery factorial [fresh]
Print JSON only. No simulation, optimization, file writes, or controller calls.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import os
import json
import sys
import numpy as np
from effort_dynamic import integrated
from effort_proxy import tcp_jacobian
from scripts.mm10.learning10 import coefs

W = Path(os.environ['W'])
V = Path(os.environ['V'])
LEVELS=(6,8,10)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def radial_frame(up):
    up=up/np.linalg.norm(up,axis=1)[:,None]
    forward=np.array([1.,0.,0.])-up[:,0:1]*up
    forward=forward/np.linalg.norm(forward,axis=1)[:,None]
    return np.stack((forward,np.cross(up,forward),up),axis=1)

def causal(p,prev,station,sincos,template,side):
    """Strictly public pre-action inputs and cached nominal template progress.
    side is a commanded direction selecting the known calibration, never a trial ID.
    """
    first=np.flatnonzero(template==4)
    if not len(first):
        return None,np.empty((0,2))
    start=int(first[0])
    # Keep four earlier complete intervals for the causal mean at opening.
    lo=max(1,start-3)
    k=np.arange(lo,len(p))
    old=p[k-1];curr=p[k]
    _,force,_=integrated(old[:,16:22],old[:,39:45],old[:,49:52],
                        curr[:,16:22],curr[:,39:45],curr[:,49:52],
                        prev[k-1,16:22],prev[k,16:22],k>start)
    tcp,_,_=tcp_jacobian(curr[:,16:22])
    assert side in ('pull','push')
    psi=np.deg2rad(45 if side=='pull' else 95)-np.arctan2(sincos[k,0],sincos[k,1])
    c,s=np.cos(psi),np.sin(psi)
    rz=np.zeros((len(k),3,3))
    rz[:,0,0]=rz[:,1,1]=c
    rz[:,1,0],rz[:,0,1],rz[:,2,2]=s,-s,1.
    B=rz@radial_frame(-curr[:,46:49])
    delta=np.linalg.solve(B[:,:2,:2].swapaxes(1,2),station[k,:,None])[:,:,0]
    hinge=np.array([.90,-.725]) if side=='pull' else np.array([-.435,-.425])
    radius=(B@tcp[:,:,None])[:,:2,0]-hinge-delta
    world=(B@force[:,:,None])[:,:2,0]
    tangent=(world[:,0]*radius[:,1]-world[:,1]*radius[:,0])/np.linalg.norm(radius,axis=1)
    filtered=np.convolve(tangent,np.ones(5)/5,mode='full')[:len(tangent)]
    active=(k>start)&np.isin(template[k],[4,5])
    proxy=np.cumsum(np.where(active,filtered,0.))*.02
    result=np.c_[k[active],proxy[active]]
    assert np.isfinite(result).all()
    return start,result

def probe(sensor,control,side,end=None):
    # The only projections admitted to the warning. No command requested now,
    # post-action force, ground-truth pose, phase, outcome, or load metadata.
    return causal(sensor[:end,:52],sensor[:end,52:75],control[:end,8:10],
                  control[:end,10:12],control[:end,3],side)

def early_details(d,control,sensor,signals,permit,r):
    enc=sensor[:,35:39]@coefs()
    gyro=np.sum(sensor[:,49:52]*-sensor[:,46:49],axis=1)
    within=(np.linalg.norm(control[:,8:10],axis=1)<.006)
    heading=abs(np.arctan2(control[:,10],control[:,11]))<np.deg2rad(.65)
    calm=(abs(enc)<.005)&(abs(gyro)<np.deg2rad(.5))
    ok=within&heading&calm&(control[:,4]>0)
    assert permit==510 and int(r['event_log'][1]['end_step'])==5218
    window=slice(permit-50,permit+1)
    assert ok[window].all() and int(control[window,5].sum())>=11
    with np.load(d/'trace.npz',allow_pickle=False) as f:
        # Verification only. The warning and command paths never see qvel.
        truth=np.linalg.norm(f['qvel'][:-1,:2],axis=1)
    bad=np.flatnonzero((truth[window]>=.005)&ok[window])+permit-50
    return dict(permit_tick=permit,permit_s=permit*.02,E2_step=5218,E2_s=10.436,early_ms=236,
                gate_ticks=51,fresh=int(control[window,5].sum()),
                wheel_projection_mm_s_max=float(abs(enc[window]).max()*1000),
                sample_violations=[dict(tick=int(i),wheel_mm_s=float(enc[i]*1000),
                       planar_mm_s=float(truth[i]*1000),supported=bool(signals[10*i,17]))
                       for i in bad],terminal_settle_first_step=5218-500+1,
                note='50 Hz wheel forward estimate stayed below 5 mm/s while several 50 Hz samples of actual planar speed exceeded it. E2 requires a continuous 500 Hz settled window. No inference about the exact intervening velocity from sparse snapshots.')

def inspect(d,plan,source,legacy=False):
    r=read(d/'result.json')
    assert digest(d/'trace.npz')==r['trace'] and r['plan']==digest(plan/'plan.json')
    assert read(d/'issued.json')['plan']==r['plan'] and not r['oracle']
    assert r['hidden_invariance']==r['decisions']
    job=r['job']; side=r['task'][:-2]
    with np.load(d/'trace.npz',allow_pickle=False) as f:
        h=f['sensor'].astype(float);x=f['control'];sig=f['signals'];u=f['applied'];imgs=f['exposure']
        assert len(imgs)==len(f['image_sha'])==r['frames']
    n=len(h)
    assert n==len(x)==len(u)==r['decisions'] and len(sig)==r['steps']
    assert (n-1)*10<len(sig)<=n*10 and np.isfinite(h).all()
    assert np.array_equal(x[:,0],np.arange(n))
    assert np.array_equal(h[:,-2],(.02*np.arange(n)).astype('f'))
    assert np.array_equal(imgs[:,0],np.arange(len(imgs))*5)
    assert np.array_equal(h[1:,68:75],u[:-1,2:])
    assert np.array_equal(x[:,-9:].astype('f'),u)
    assert np.all(h[:,-1]<=h[:,-2]) and np.all(h[:,-2]-h[:,-1]<.101)
    assert np.array_equal(h[imgs[:,0].astype(int),-1],h[imgs[:,0].astype(int),-2])
    if source=='recovery':assert len(imgs)==(n+4)//5
    start,z=probe(h,x,side)
    if start is not None:
        assert start==r['sw']
        cut=min(n,start+73)
        # Prefix truncation and hidden field substitution must leave estimates unchanged.
        masked=x[:cut].copy();masked[:,[1,*range(15,x.shape[1])]]=np.nan
        q0,z0=probe(h,masked,side,cut)
        prefix=z[z[:,0]<cut]
        assert q0==start and np.allclose(prefix,z0,rtol=1e-10,atol=1e-11)
    else:assert r['sw'] is None
    permit_ticks=np.flatnonzero(x[:,7]>0)
    permit=int(permit_ticks[0]) if len(permit_ticks) else None
    assert permit==(r['entry'] or {}).get('tick')
    event2=int(r['event_log'][1]['end_step']) if r['events']>=2 else None
    early=permit is not None and (event2 is None or permit*10<event2)
    if permit is not None:assert early==r['entry']['early']
    detail=early_details(d,x,h,sig,permit,r) if legacy and source=='reg1' and r['task']=='pull25' else None
    # Ground-truth scoring starts only here.
    category='success' if r['full'] else 'other_failure'
    if r['failure']=='grip_base_handle_or_load_limit':
        category='TCP' if sig[-1,2]>.005 else ('force' if sig[-1,1]>6 else 'other_failure')
    arm=job.get('variant') or job.get('controller','K')
    if source=='recovery':arm=job['condition']+'/'+job['mode']
    row=dict(source=source,key=r['key'],root=r['root'],task=r['task'],arm=arm,
             load=job['load'],category=category,full=r['full'],events=r['events'],
             n=n,hidden_checked=r['hidden_invariance'],frames=len(imgs),permit=permit,
             E2_step=event2,early=early,E2_minus_permit_ms=None if permit is None or event2 is None else (event2-permit*10)*2,
             start=start,eligible_ticks=len(z),peak_Ns=float(z[:,1].max()) if len(z) else None,
             terminal_step=r['steps'],thresholds={})
    for limit in LEVELS:
        flags=np.flatnonzero(z[:,1]>=limit)
        row['thresholds'][str(limit)]=int(z[flags[0],0]) if len(flags) else None
    return row,z,detail

def alarms(rows,limit,kind='thresholds'):
    def stats(selected):
        subset=[r for r in selected if r['eligible_ticks']>0]
        yes=[r for r in subset if r[kind][str(limit)] is not None]
        no=[r for r in subset if r[kind][str(limit)] is None]
        lead=[round((r['terminal_step']-10*r[kind][str(limit)])*.002,3) for r in yes if r['category'] in ('TCP','force')]
        return dict(n=len(selected),eligible=len(subset),unexposed=len(selected)-len(subset),
                    alarms=len(yes),missed_TCP=sum(r['category']=='TCP' for r in no),
                    missed_force=sum(r['category']=='force' for r in no),
                    false_alarm_success=sum(r['full'] for r in yes),
                    other_failure_alarms=sum(r['category']=='other_failure' for r in yes),
                    leads_s=lead)
    return dict(all=stats(rows),by_outcome={cat:stats([r for r in rows if r['category']==cat])
                   for cat in ('TCP','force','success','other_failure')})

def aggregate(rows):
    return dict(n=len(rows),roots=len({r['root'] for r in rows}),permits=sum(r['permit'] is not None for r in rows),
                early=sum(r['early'] for r in rows),no_E2=sum(r['E2_step'] is None for r in rows),
                hidden_checked=sum(r['hidden_checked'] for r in rows),
                outcomes=dict(Counter(r['category'] for r in rows)),
                shadow={str(t):alarms(rows,t) for t in LEVELS},timer={str(t):alarms(rows,t,'timer') for t in LEVELS})

def group(rows):
    arms=defaultdict(list);roots=defaultdict(list)
    for r in rows:
        arms[r['arm']].append(r);roots[r['root']].append(r)
    return dict(total=aggregate(rows),per_arm={k:aggregate(v) for k,v in arms.items()},
                per_root={k:aggregate(v) for k,v in roots.items()},rows=rows)

def main(names,partial=False):
    assert set(names)<=set(['recovery','factorial','fresh'])
    pools=defaultdict(list);early=[];traces={}
    original=read(V/'verified.json')
    assert digest(V/'verified.json')==read(W/'src/D003.json')['evidence']['sha256']
    for source in ['reg1','newpanel']:
        for item in original['panels'][source]['rows']:
            if not item['task'].startswith('pull') or item['job']['controller']!='K':continue
            row,z,detail=inspect(V/source/item['key'],V/source,source,True)
            pools['old_K'].append(row);traces[(source,row['key'])]=z
            if detail is not None:early.append(dict(key=row['key'],**detail))
    base=pools['old_K']
    assert len(base)==12 and len(early)==3
    timing={str(t):int(np.median([r['thresholds'][str(t)]-r['start'] for r in base if r['thresholds'][str(t)] is not None])) for t in LEVELS}
    for name in names:
        d=W/name;plan=read(d/'plan.json')
        assert plan['decision_sha']==digest(W/'src/D003.json')
        for key in plan['jobs']:
            if partial and not (d/key/'result.json').exists():continue
            row,z,_=inspect(d/key,d,name)
            pools[name].append(row);traces[(name,key)]=z
    for rows in pools.values():
        for r in rows:
            z=traces[(r['source'],r['key'])];r['timer']={}
            for lim,ticks in timing.items():
                flags=np.flatnonzero(z[:,0]>=r['start']+ticks) if len(z) else []
                r['timer'][lim]=int(z[flags[0],0]) if len(flags) else None
            for key in ('thresholds','timer'):
                r[key+'_lead_s']={k:round(.002*(r['terminal_step']-10*v),3) if v is not None and r['category'] in ('TCP','force') else None for k,v in r[key].items()}
    ref={str(t):alarms(base,t)['all'] for t in LEVELS}
    assert [min(ref[str(t)]['leads_s']) for t in LEVELS]==[.910,.450,.010]
    assert all(v['false_alarm_success']==2 and v['missed_TCP']==0 and v['missed_force']==1 for v in ref.values())
    result=dict(physics_steps=0,updates=0,read_only=True,partial=partial,estimate='Signed resistive impulse of prior complete 20ms intervals, five-sample trailing average, template phase 4/5 only. No action authority. Pull geometry fixed; push uses calibrated rear station and 95-degree yaw.',
        clocks='Full 50 Hz timestamps with prefix exposure hashes and 10 Hz wrist observations. Stored timestamps after camera shutdown are clock placeholders and excluded from scoring. Arm+jaw previous receipt checked exactly. No post-command measurements in warning.',
        validation='All 6/8/10 thresholds reproduce prior pull-K misses, false positives and minimum leads. Warning recomputed after truncating future and masking judge, label and command fields. Hidden-invariance counts refer to independent command checks recorded by the runner.',
        definition='Eligible = at least one causally completed interval after template opening. Success with warning = false alarm. TCP or force terminal failure without warning = miss. Pre-opening failures kept in full denominator and listed separately. Lead uses terminal 2ms step minus pre-action decision time, no success leads. Repeated conditions within one root are correlated.',
        primary_Ns=8,timer_definition='Per-threshold median time of first alarms on the 12 old D002 K pulls, fixed before D003 scoring. Timer available on the same template ticks as impulse.',timer_ticks=timing,
        early_236_ms=early,panels={name:group(v) for name,v in pools.items()},script_sha256=digest(Path(__file__)))
    return result

if __name__=='__main__':
    print(json.dumps(main([a for a in sys.argv[1:] if a!='--partial'],'--partial' in sys.argv),allow_nan=False))
