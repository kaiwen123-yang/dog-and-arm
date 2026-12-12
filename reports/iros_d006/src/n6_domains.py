"""D006 read-only 22domain audit. No physics integration, generation or dispatch.

Usage: python -B "$G/src/n6_domains.py" [--complete]
Compare the same two controllers in every cell. Validate observed arm paths,
the original end-of-episode parameter assertions and a separate in-memory
reconstruction of the two registered MuJoCo coefficients.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from n6_panel import (G,F,R,SPLIT,scene,fingerprint,provenance,read,sha,same,checked,
                      exists,comparison,totals,method_summary,last_line,LEVELS,table)


PLAN=G/'plans/22domain.json'
DIGEST='dd5c4e47e4412177d10c99a03e79855a9ed0e3a346f7adafcde4c2a4cc1e7c30'
MODEL=R.parent/'mm09-20261210/B/native-models/pull.mjb'
METHODS=('refined','policy')
INDEX=(49,53)
CELLS=('00','01','10','11')


def prepare():
    assert __debug__ and sha(PLAN)==DIGEST
    wave=read(PLAN)
    assert wave['decision']==sha(G/'src/decision.json') and wave['name']=='22domain'
    for p,h in wave['sources'].items():assert sha(G/'src'/p)==h,p
    assert sha(F/'src/native5_run.py')=='7e0c84ef77d6697c0c17bd7a48e18d6ce8b21c2fd730e94aa16d0cb3b8143bd4'
    assert sha(G/'src/n6_run.py')=='cc19959d4b9dda7c2ac33c619acc83a28d35a318d301b094ebb13fea19a64fc3'
    assert sha(G/'src/n6_source.py')=='2adf0a4242b2c95e0a06459363e000af05d15d970afd72e6d9d68ecec86dc665'
    assert sha(MODEL)==read(MODEL.parents[2]/'lock.json')['models']['pull']
    assert mj.__version__=='3.3.0'
    assert sha(MODEL)=='3b9160d484ea482c6eb0dc052e8ae9d229eeb3994db396e099ad5551cff07bba'
    base,_=provenance()
    old={fingerprint(s) for s in base.values()}
    old.update(read(R/'jobs/domain-train-pull15-00-nominal/domain_plan.json')['partitions'].values())
    old.update(read(p)['root'] for p in (F/'jobs').glob('*/native_plan.json'))
    old.update(v['root'] for v in read(R/'src/panel.json')['K'])
    roots={i:scene(SPLIT,i) for i in INDEX}
    found={fingerprint(s) for s in roots.values()}
    assert len(found)==2 and found.isdisjoint(old)
    fixed=table()
    rng=random.Random(121206)
    jobs={}
    for i,arm in ((49,'low_carry'),(53,'high_carry')):
        damping=round(rng.uniform(.22,.38),6)
        scale=round(rng.uniform(.8,1.),6)
        for level,lo,hi in [('hi',2.75,3.2),('mid',1.30,1.94),('lo',.15,.55)]:
            friction=round(rng.uniform(lo,hi),6)
            for cell in CELLS:
                name='dom%d_%s_%s'%(i,level,cell)
                src=dict(index=i,load=level)
                if cell[0]=='1':src.update(friction=friction,damping=damping)
                if cell[1]=='1':src.update(arm=arm,scale=scale)
                spec=wave['tasks'][name]
                assert spec['source']==src and spec['mode']=='full' and spec['worker']=='team6_run.py'
                assert not spec.get('cutoff') and not spec.get('stop_tick') and not spec.get('prefix_from')
                assert spec['candidates']==[fixed[k] for k in METHODS]
                jobs[name]=src
    assert set(jobs)==set(wave['tasks'])
    return roots,jobs


def model_readback(src):
    # Reconstruct in a new MjModel. The original MjModel objects were ephemeral.
    # Native5 Run.trace asserted both coefficients after each run before
    # committing the trace. This check independently tests the registered values.
    model=mj.MjModel.from_binary_path(str(MODEL))
    i=model.joint('door_single_hinge').dofadr.item()
    assert model.opt.timestep==.002 and model.dof_damping[i]==.3 and model.dof_frictionloss[i]==.1
    mu=src.get('friction',LEVELS[src['load']])
    b=src.get('damping',.30)
    model.dof_frictionloss[i]=mu
    model.dof_damping[i]=b
    actual=dict(friction=float(model.dof_frictionloss[i]),damping=float(model.dof_damping[i]))
    assert actual==dict(friction=mu,damping=b)
    return model,actual


def arc(q):
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    t=np.linspace(0.,s[-1],129)
    return np.column_stack([np.interp(t,s,v) for v in q.T]),float(s[-1])


def endpoint(model,pose):
    d=mj.MjData(model)
    site=model.site('p4_grasp').id
    out=np.empty((len(pose),3))
    for k,q in enumerate(pose):
        d.qpos[:]=q
        mj.mj_kinematics(model,d)
        out[k]=d.site_xpos[site]
    return out


def rms(z):
    return float(np.sqrt(np.mean(z*z)))


def first(x):
    z=np.flatnonzero(x)
    return int(z[0]) if len(z) else None


def measure(name,tag,src,expected,model,realized):
    label=name+':'+tag
    m,r,a,s=checked(label)
    assert s['wave']=='22domain.json' and s['wave_sha']==DIGEST
    assert r['from_zero'] and not r['truncated'] and r['origin']==0 and r['physics_steps']==r['steps']
    assert m['source']==src and m['scene']==expected and m['task']=='pull25'
    assert m['load']==src['load'] and m['arm']==src.get('arm','reference') and m['scale']==src.get('scale',1.)
    assert all(m[k]==v for k,v in realized.items())
    # D004's actions differ on a smooth pulse over ticks 105..310. Compare
    # measured states at identical times and by normalized six-joint arc length.
    n=min(len(a['sensor']),311)
    q=a['sensor'][:n,16:22].astype(float)
    pos=endpoint(model,a['qpos'][:n])
    assert r['entry'] is None or r['entry']['tick']>=n
    loaded=a['signals'][np.isin(a['signals'][:,0],(4,5))]
    summary=dict(s,task='pull25',root=m['root'],index=src['index'],load=src['load'],
                 arm=m['arm'],scale=m['scale'],max_tilt_deg=float(a['wheel'][:,16].max()),
                 finger_normal_peak_N=[float(loaded[:,k].max()) if len(loaded) else None
                                       for k in (11,12)],**realized)
    # Retain compact numeric slices only until the four-cell comparisons are done.
    motion=dict(angles=q,tip=pos,arm_request=a['applied'][:n,2:8].copy(),
                hinge=a['signals'][:,3].copy(),net=a['signals'][:,1].copy(),
                initial=a['qpos'][0].copy(),velocity=a['qvel'][0].copy())
    return summary,motion


def difference(x,y,left,right,axis):
    assert same(x['initial'],y['initial']) and same(x['velocity'],y['velocity'])
    n=min(len(x['angles']),len(y['angles']))
    nsub=min(len(x['hinge']),len(y['hinge']))
    q=x['angles'][:n]
    p=y['angles'][:n]
    a,la=arc(q)
    b,lb=arc(p)
    err=x['arm_request'][:n]-y['arm_request'][:n]
    tip=1000*(y['tip'][:n]-x['tip'][:n])
    dh=y['hinge'][:nsub]-x['hinge'][:nsub]
    df=y['net'][:nsub]-x['net'][:nsub]
    steady=float(np.median(tip[160:236,2])) if n>=236 else None
    cmd=first((err!=0).any(1))
    actual=first((abs(p-q)>1.e-6).any(1))
    ref=dict(left=left['label'],right=right['label'],axis=axis,index=left['index'],
             load=left['load'],common_ticks=n,common_substeps=nsub,
             command_first=cmd,measured_first=actual,clock_rms_rad=rms(p-q),
             arc_rms_rad=rms(b-a),arc_lengths_rad=[la,lb],
             peak_angle_difference_rad=float(abs(p-q).max()),peak_tcp_distance_mm=float(np.linalg.norm(tip,axis=1).max()),
             median_tcp_z_delta_mm=steady,first_hinge_change_step=first(abs(dh)>1.e-9),
             peak_hinge_delta_deg=float(abs(dh).max()),peak_force_delta_N=float(abs(df).max()),
             left_full=left['full'],right_full=right['full'],
             E12_delta=int(right['full'])-int(left['full']),clean_delta=int(right['clean_full'])-int(left['clean_full']),
             early_delta=int(right['early'])-int(left['early']),
             new_failure_types=sorted(set(right['violations'])-set(left['violations'])))
    if axis=='arm':
        sign=-1 if right['arm']=='low_carry' else 1
        ref['verified_change']=bool(n==311 and cmd is not None and actual is not None
                                     and ref['arc_rms_rad']>1.e-4 and steady is not None and steady*sign>1.)
    else:
        assert left['arm']==right['arm'] and left['scale']==right['scale']
        assert left['friction']!=right['friction'] and left['damping']!=right['damping']
        ref['verified_change']=bool(ref['peak_hinge_delta_deg']>1.e-9 or ref['peak_force_delta_N']>1.e-7)
    return ref


def edge_stats(data):
    return dict(n=len(data),verified_changes=sum(x['verified_change'] for x in data),
                gains=[x['right'] for x in data if x['E12_delta']>0],
                losses=[x['right'] for x in data if x['E12_delta']<0],
                early_added=[x['right'] for x in data if x['early_delta']>0],
                clean_delta=sum(x['clean_delta'] for x in data),
                unchanged=[x['right'] for x in data if not x['verified_change']])


def audit():
    roots,jobs=prepare()
    missing,invalid,rows,edges,interactions=[],[],[],[],[]
    results={}
    for index in INDEX:
        for level in LEVELS:
            data={}
            for cell in CELLS:
                name='dom%d_%s_%s'%(index,level,cell)
                if not exists(name+':policy'):
                    missing.append(name)
                    continue
                try:
                    source=jobs[name]
                    model,readback=model_readback(source)
                    values={}
                    for tag in METHODS:
                        z,x=measure(name,tag,source,roots[index],model,readback)
                        values[tag]=z,x
                    grouped={z['label']:z for z,_ in values.values()}
                    pair=comparison(name+':refined',name+':policy',grouped)
                    pair.update(cell=cell,model_reconstruction=readback,native_parameter_assertion_passed=True)
                    rows.append(pair)
                    results.update(grouped)
                    data[cell]=values
                except Exception as exc:
                    invalid.append(dict(key=name,error=repr(exc),line=last_line(exc)))
            for tag in METHODS:
                for l,r,axis in [('00','01','arm'),('10','11','arm'),('00','10','environment'),('01','11','environment')]:
                    if l not in data or r not in data:continue
                    try:
                        a,x=data[l][tag];b,y=data[r][tag]
                        edges.append(dict(method=tag,**difference(x,y,a,b,axis)))
                    except Exception as exc:
                        invalid.append(dict(key=[index,level,tag,l,r],error=repr(exc),line=last_line(exc)))
                if len(data)==4:
                    e={k:int(data[k][tag][0]['full']) for k in CELLS}
                    interactions.append(dict(index=index,load=level,method=tag,E12=e,
                                             interaction=e['11']-e['10']-e['01']+e['00']))
    summaries={}
    for tag in METHODS:
        subset=[v for k,v in results.items() if k.endswith(':'+tag)]
        summaries[tag]=dict(
            overall=method_summary(subset),
            by_cell={k:method_summary([v for v in subset if v['label'].split(':')[0].endswith(k)]) for k in CELLS},
            by_load={k:method_summary([v for v in subset if v['load']==k]) for k in LEVELS},
            switches={axis:edge_stats([v for v in edges if v['method']==tag and v['axis']==axis])
                      for axis in ('arm','environment')})
    return dict(plan_sha=DIGEST,model_sha=sha(MODEL),physical_steps_added=0,training_updates=0,
        verified_complete=not missing and not invalid and len(results)==48 and len(rows)==24 and len(edges)==48,
        all_switches_distinguishable=len(edges)==48 and all(v['verified_change'] for v in edges),
        missing=missing,invalid=invalid,roots={i:fingerprint(s) for i,s in roots.items()},
        verified_episode_steps=sum(v['steps'] for v in results.values()),method_results=summaries,
        refined_to_policy=totals(rows),by_cell={k:totals([r for r in rows if r['cell']==k]) for k in CELLS},
        pairs=rows,edges=edges,interactions=interactions,episodes=results,
        definitions=dict(cell='First bit changes hinge friction and damping together, second changes carry action.',
            movement='Ticks 0..310. Six-joint encoder RMS in rad on time and 129 equally spaced normalized arc lengths. TCP Z is a world-frame FK check over ticks 160..235.',
            verification='Different carry needs a measured actuator and state change, >1e-4 rad arc RMS and expected signed median TCP height shift >1 mm. Environment checks both coefficients and a hinge or force difference.',
            parameters='Native trace saving asserts exact end-of-run MuJoCo coefficients. Separate in-memory reconstruction reads them back from the same base MJB. Original mutable models were not archived.',
            caveat='Two independent roots. Carry type fixed by root, 49 low and 53 high. Correlated comparisons. No separate identification of friction and damping effects.'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--complete',action='store_true')
    ns=p.parse_args()
    report=audit()
    print(json.dumps(report,allow_nan=False))
    if report['invalid'] or (ns.complete and not report['verified_complete']):sys.exit(1)
