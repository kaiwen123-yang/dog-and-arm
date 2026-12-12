"""Independent D006 full-start panel audit. JSON stdout, no integration or writes.

Default covers 20panel. Add --ablate for the separate 21ablate contrasts.
--complete requires every requested condition to be sealed and valid.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

from scripts.mm09.common import scene
from n6_pairs import G,F,read,sha,checked,exists,pair,same,maximum
from fresh_check import LEVELS,TASKS,last_line

R=Path(os.environ['R'])
INDEX=range(40,48)
CUT=(41,45)
CORE=('K','refined','policy')
METHODS=('analytic','conv','tx9','clock','arm','no_leg','no_wheel','fixed','time','zeroD','no_trim')
SPLIT='iros-01a26974-d006-native-dev'
PANELS={'20panel':'1c010cfba2cda43c0e95ad1015f2460fb58a316ba290046430bd37d05d5bd657',
        '21ablate':'90b9120e8911db24c07b3af29cde7d3a0e5803cfbefc3f000ee6209c82d55eb8'}
SUBSTITUTIONS={
    'analytic':dict(sense='analytic',axial_observer='analytic'),
    'conv':dict(axial_observer='body5'),'tx9':dict(sense='tx9'),
    'clock':dict(sense='clock',axial_observer='clock',drift='time',scheduled_pose=True),
    'arm':dict(pre_z=0.,pre_pitch=0.,pre_v=0.,height=0.,pitch=0.,posture='none',vx=0.,wz=0.),
    'no_leg':dict(pre_z=0.,pre_pitch=0.,height=0.,pitch=0.,posture='none'),
    'no_wheel':dict(pre_v=0.,vx=0.,wz=0.),'fixed':dict(scheduled_pose=True),'time':dict(drift='time'),
    'zeroD':dict(drift='none'),'no_trim':dict(pre_v=0.,pre_z=0.,pre_pitch=0.)}


def table():
    p=F/'plans/24refine.json'
    assert sha(p)=='d9d3c0c756e096b8e323776cbdcf37c3311c361f53d3aec72e6c516f74f68e1a'
    prior=read(p)['tasks']['phase16_lo']['candidates'][1]
    del prior['id']
    p=G/'plans/19pitch.json'
    assert sha(p)=='04d1b53b3be8e835fb41442e9ed1018b16ef954821b7f6a9f2952ba9a88b6acd'
    target=read(p)['tasks']['pitch03']['candidates'][0]
    del target['id']
    routes=dict(pull15=dict(prior['pull15'],mode='adaptive'),pull25=target,push='K')
    choices=dict(K=dict(id='K'),refined=dict(id='refined',mode='ref',task=prior),policy=dict(id='policy',routes=routes))
    for tag,changes in SUBSTITUTIONS.items():
        subset=copy.deepcopy(routes)
        subset['pull25'].update(changes)
        choices[tag]=dict(id=tag,routes=subset)
    return choices


def fingerprint(s):
    payload=json.dumps([s['side'],s['goal'],s['perturbation']],sort_keys=True,separators=(',',':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def provenance():
    d=R/'jobs/domain-train-pull15-00-nominal'
    assert sha(d/'result.json')==read(R/'receipts/domain-train-pull15-00-nominal.json')['result_sha']
    assert sha(d/'domain_plan.json')==read(d/'result.json')['plan']
    registered=set(read(d/'domain_plan.json')['partitions'].values())
    assert len(registered)==80
    assert sha(R/'src/panel.json')==read(R/'src/decision.json')['abc']['k_table_sha256']
    old={r['root'] for r in read(R/'src/panel.json')['K']}
    old.update(fingerprint(s) for s in read(R/'jobs/abc_gate/result.json').get('scenes',[]))
    d005=set()
    for p in (F/'jobs').glob('*/native_plan.json'):
        v=read(p)
        assert v['root']==fingerprint(v['scene'])
        d005.add(v['root'])
    fresh={i:scene(SPLIT,i) for i in INDEX}
    roots={i:fingerprint(s) for i,s in fresh.items()}
    assert len(set(roots.values()))==8 and set(roots.values()).isdisjoint(registered|old|d005)
    return fresh,dict(fingerprints=roots,D004_domain=len(registered),D004_reference=len(old),
                      D005_native=len(d005),prior_intersection=[],key=['side','goal','perturbation'])


def register(name,cut):
    p=G/'plans'/(name+'.json')
    digest=sha(p)
    assert digest==PANELS[name]
    wave=read(p)
    assert wave['name']==name and wave['decision']==sha(G/'src/decision.json')
    for f,h in wave['sources'].items():assert sha(G/'src'/f)==h,f
    methods=METHODS if cut else CORE
    choices={}
    jobs=[]
    for i in (CUT if cut else INDEX):
        for label in LEVELS:
            k=('cut' if cut else 'panel')+'%02d_%s'%(i,label)
            s=wave['tasks'][k]
            assert s['source']==dict(index=i,load=label) and s['mode']=='full'
            assert not s.get('prefix_from') and not s.get('stop_tick') and not s.get('cutoff')
            assert s['worker']=='team6_run.py' and s['worker'] in wave['sources']
            ids=[v['id'] for v in s['candidates']]
            assert sorted(ids)==sorted(methods)
            if not cut:assert tuple(ids)==CORE
            for candidate in s['candidates']:
                assert choices.setdefault(candidate['id'],candidate)==candidate,(k,'method varies by condition')
            jobs.append(k)
    assert set(wave['tasks'])==set(jobs)
    expected=table()
    for tag in methods: assert choices[tag]==expected[tag],('unexpected registered parameters',tag)
    return wave,digest,choices


def fade(x):
    z=np.clip(x,0.,1.)
    return z**3*(10.+z*(-15.+6.*z))


def inspect(label,wave,digest,expected):
    m,r,a,summary=checked(label)
    name,tag=label.split(':')
    spec=wave['tasks'][name]
    assert m['scene']==expected and m['source']==spec['source']
    assert m['load']==spec['source']['load'] and m['friction']==LEVELS[m['load']] and m['damping']==.3
    assert m['arm']=='reference' and m['scale']==1. and m['task']==TASKS[m['source']['index']%4]
    assert summary['wave_sha']==digest and summary['wave']==wave['name']+'.json'
    assert r['from_zero'] and not r['truncated'] and r['origin']==0 and r['physics_steps']==r['steps']
    assert r['clean_full']==(r['full'] and not r['early'])
    h=a['aux']
    s=a['signals']
    l=a['low']
    loading=np.isin(s[:,0],[4,5])
    w=a['wheel']
    assert same(l[:,:2],h[:,15:17]) and same(a['roll'],h[:,18])
    assert np.isfinite(h).all() and np.isfinite(l).all()
    d=r['detail']
    result=dict(summary,root=m['root'],task=m['task'],load=m['load'],
        loaded_bilateral_steps=int(s[loading,6].sum()),loaded_steps=int(loading.sum()),
        finger_normal_peak_N=[maximum(s[loading,k]) for k in (11,12)],
        min_wheel_normal_N=[float(v) for v in w[loading,:4].min(axis=0)] if loading.any() else [],
        max_tilt_deg=maximum(w[:,16]),height_command_peak_m=maximum(abs(l[:,0])),
        pitch_command_peak_rad=maximum(abs(l[:,1])),roll_command_peak_rad=maximum(abs(a['roll'])),
        pose_delta_peak_rad=maximum(abs(l[:,2:14])),route=d.get('route6'),
        turn=d.get('turn_applied'),pre_x_m=d.get('pre_x'),trim=d.get('trim'),
        extra_ticks=d.get('extra_ticks'),first_pre=d.get('first_pre'),max_gate=d.get('max_gate'))
    if tag in ('arm','no_leg','K'):assert not np.any(l[:,:14]) and not np.any(a['roll'])
    if tag in ('arm','no_wheel'):assert not np.any(h[:,13:15])
    if r['task']=='pull25' and tag not in ('refined','K'):
        cfg=r['cfg']['routes']['pull25']
        assert d['route6']=='axial' and d['model6']==cfg['sense'] and d['axial_observer']==cfg['axial_observer']
        assert d['extra_ticks']==cfg['extra_ticks']==20
        assert d['scheduled_pose']==cfg.get('scheduled_pose',False)
        t=a['control'][:,2]-d['begin4']
        hit=np.flatnonzero(t==-119)
        if len(hit):
            x=float(a['control'][hit[0]-1,8])
            trim=float(fade((x-cfg.get('dead',.00045))/.0021))
            assert abs(x-d['pre_x'])<1.e-10 and abs(trim-d['trim'])<1.e-10
            envelope=trim*fade((t+118)/18)*fade((cfg['pre_end']-t)/18)
            for column,key in [(-3,'pre_v'),(-2,'pre_z'),(-1,'pre_pitch')]:
                assert np.allclose(envelope*cfg[key],h[:,column],atol=1.e-10,rtol=0)
            result.update(trim_velocity_peak=maximum(abs(h[:,-3])),trim_height_peak=maximum(abs(h[:,-2])),
                          trim_pitch_peak=maximum(abs(h[:,-1])))
        if np.any(t==48):assert d['turn_applied']==bool(d['light']<.5)
    return result


def comparison(left,right,cases,exact=False):
    p=pair(left,right,exact=exact)
    assert p['comparable_E12']
    d=p['comparison']
    a,b=cases[left],cases[right]
    return dict(left=left,right=right,task=p['task'],side=p['task'][:-2],
        root=p['root'],load=p['load'],index=p['source']['index'],
        left_full=a['full'],right_full=b['full'],left_clean=a['clean_full'],right_clean=b['clean_full'],
        left_early=a['early'],right_early=b['early'],new_early=p['new_early'],
        new_failure_types=p['new_failure_types'],E12_delta=p['delta_E12'],clean_delta=p['delta_clean_E12'],
        command_first_ms=p['command_first_ms'],command_ms_after_left_open=p['command_ms_after_left_open'],
        identical=p['identical_physical_and_events'],**d)


def totals(rows):
    return dict(pairs=len(rows),roots=len({r['root'] for r in rows}),
                left_E12=sum(r['left_full'] for r in rows),right_E12=sum(r['right_full'] for r in rows),
                left_clean_E12=sum(r['left_clean'] for r in rows),right_clean_E12=sum(r['right_clean'] for r in rows),
                left_early=sum(r['left_early'] for r in rows),right_early=sum(r['right_early'] for r in rows),
                changed=sum(r['changed'] for r in rows),identical=sum(r['identical'] for r in rows),
                delta_E12=sum(r['E12_delta'] for r in rows),delta_clean_E12=sum(r['clean_delta'] for r in rows),
                gains=[r['right'] for r in rows if r['E12_delta']>0],
                losses=[r['right'] for r in rows if r['E12_delta']<0],
                clean_gains=[r['right'] for r in rows if r['clean_delta']>0],
                clean_losses=[r['right'] for r in rows if r['clean_delta']<0],
                new_early=[r['right'] for r in rows if r['new_early']],
                new_adverse={r['right']:r['new_failure_types'] for r in rows if r['new_failure_types']})


def group(rows,field):
    return {k:totals([r for r in rows if r[field]==k]) for k in sorted({r[field] for r in rows})}


def method_summary(rr):
    fields=('peak_N','loaded_peak_N','pre_E4_peak_N','noncontact_peak_N','loaded_tcp_mm',
            'loaded_station_mm','loaded_heading_deg','initial_unsupported_steps','subsequent_unsupported_steps',
            'loaded_unsupported_steps','longest_unsupported_steps','loaded_slip_m_s','slip_violation_streak',
            'early_ms','max_tilt_deg','loaded_missing_bilateral')
    return dict(n=len(rr),roots=len({r['root'] for r in rr}),E12=sum(r['full'] for r in rr),
                clean_E12=sum(r['clean_full'] for r in rr),early=sum(r['early'] for r in rr),
                peak_loaded_finger_normal_N=[max((r['finger_normal_peak_N'][i] for r in rr if r['finger_normal_peak_N'][i] is not None),default=None) for i in (0,1)],
                E4_to_E7={str(i):sum(r['events']>=i for r in rr) for i in (4,5,6,7)},
                max_values={k:max((r[k] for r in rr if r[k] is not None),default=None) for k in fields},
                new_support_interruptions=[r['label'] for r in rr if r['subsequent_unsupported_steps']],
                failures={r['label']:r['violations'] for r in rr if not r['full']})


def audit(ablate=False):
    assert __debug__
    fresh,roots=provenance()
    wave,digest,choices=register('20panel',False)
    second=None
    if ablate:second,second_hash,cuts=register('21ablate',True)
    cases={}
    primary={'K_to_refined':[],'K_to_policy':[],'refined_to_policy':[]}
    panel={}
    missing=[]
    invalid=[]
    for i in INDEX:
        for level in LEVELS:
            name='panel%02d_%s'%(i,level)
            group_ids=[name+':'+k for k in CORE]
            if not exists(group_ids[0]):
                missing.extend(group_ids)
                continue
            try:
                block={label:inspect(label,wave,digest,fresh[i]) for label in group_ids}
                k,ref,policy=group_ids
                inherited=TASKS[i%4]!='pull25'
                push=TASKS[i%4].startswith('push')
                p0=comparison(k,ref,block,push)
                p1=comparison(k,policy,block,push)
                p2=comparison(ref,policy,block,inherited)
                primary['K_to_refined'].append(p0)
                primary['K_to_policy'].append(p1)
                primary['refined_to_policy'].append(p2)
                panel[i,level]=policy
                cases.update(block)
            except Exception as exc:
                invalid.append(dict(key=name,error=repr(exc),line=last_line(exc)))
    comparisons={}
    if second:
        comparisons={k:[] for k in METHODS}
        for i in CUT:
            for level in LEVELS:
                name='cut%02d_%s'%(i,level)
                if (i,level) not in panel or not exists(name+':arm'):
                    missing.extend(name+':'+tag for tag in METHODS)
                    continue
                policy=panel[i,level]
                for tag in METHODS:
                    label=name+':'+tag
                    try:
                        row=inspect(label,second,second_hash,fresh[i])
                        cases[label]=row
                        comparisons[tag].append(comparison(label,policy,cases))
                    except Exception as exc:
                        invalid.append(dict(key=label,error=repr(exc),line=last_line(exc)))
    expected=72+(66 if ablate else 0)
    complete=not missing and not invalid and len(cases)==expected
    data=dict(verified_complete=complete,physical_steps_added=0,training_updates=0,
        panel_sha=digest,ablation_sha=second_hash if ablate else None,
        method_table=choices,ablation_table=cuts if ablate else None,
        expected=dict(roots=8,primary_conditions=24,primary_starts=72,ablation_starts=66 if ablate else 0),
        disjoint=roots,missing=missing,invalid=invalid,verified_starts=len(cases),
        verified_physics_steps=sum(r['steps'] for r in cases.values()),
        by_method={tag:method_summary([r for label,r in cases.items() if label.endswith(':'+tag)])
                   for tag in (*CORE,*METHODS) if tag in CORE or ablate},
        primary={k:totals(v) for k,v in primary.items()},
        by_task={k:group(v,'task') for k,v in primary.items()},
        by_side={k:group(v,'side') for k,v in primary.items()},
        by_load={k:group(v,'load') for k,v in primary.items()},
        by_index={k:group(v,'index') for k,v in primary.items()},
        ablation_to_policy={k:totals(v) for k,v in comparisons.items()},
        ablation_by_load={k:group(v,'load') for k,v in comparisons.items()},
        primary_rows=primary,ablation_rows=comparisons,cases=cases,
        definitions=dict(direction='Right minus left. Each ablation is left and frozen policy is right.',
           early='Permission precedes E2. Clean E12 excludes any such start. All episodes start independently at frame zero.',
           support='Initial unsupported steps before all wheels touch are separate from subsequent loss of support.',
           force='Loaded = native open or hold. Finger normal loads in N, no contact area or pressure inferred.',
           precision='Clipped binary64 leg and wheel targets, binary32 high9 and drive. Common measured history and 2 ms states are compared exactly up to the first changed command.',
           limits='Event dwell fields are checked where logged. Native-only checks (stow, substep yaw rate, unexpected contacts) rely on hash-bound judge receipts.'))
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--ablate',action='store_true')
    parser.add_argument('--complete',action='store_true')
    parser.add_argument('--roots-only',action='store_true')
    args=parser.parse_args()
    if args.roots_only:
        print(json.dumps(provenance()[1]))
    else:
        report=audit(args.ablate)
        print(json.dumps(report,allow_nan=False))
        if report['invalid'] or (args.complete and not report['verified_complete']):sys.exit(1)
