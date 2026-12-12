"""Read-only D005 20transfer audit. Print one JSON document to stdout.

Use --complete to require the frozen 24 pairs and all 60 ablations.
Use --roots-only before registration to check the new source identities.
Use --plan-sha <sha256> to pin the independently retained registration.
No training, control calls, rendering, integration, file writes or dispatch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scripts.mm09.common import scene
from native5_check import F,read,sha,same,first,load
from fresh_check import grade,summary,LEVELS,TASKS,last_line


R=Path(os.environ['R'])
PLAN=F/'plans/20transfer.json'
REGISTERED='9c794f34b5ef982ddfb2067b3d8d2a2fc7f07324ebdf4b3d49d5084d8fe6c20f'
METHODS=('clock','analytic','arm','no_leg','no_wheel')
INDEX=range(8,16)
SPLIT='iros-01a26974-d005-native-dev'


def key(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def fingerprint(s):
    return key([s['side'],s['goal'],s['perturbation']])


def distinct():
    # Validate all 80 D004 roots, including the never-executed design rows,
    # and the actual D004 baselines. Exclude all eight first-panel D005 roots.
    ledger=R/'jobs/domain-train-pull15-00-nominal'
    assert sha(ledger/'result.json')==read(R/'receipts/domain-train-pull15-00-nominal.json')['result_sha']
    assert sha(ledger/'domain_plan.json')==read(ledger/'result.json')['plan']
    domain=read(ledger/'domain_plan.json')
    assert key(domain['partitions'])==domain['partition']=='5462f643bbac8ac69a8898cabb5ea39f4da1303efbeddd9e3a0bae4e78ca196e'
    d004=set(domain['partitions'].values())
    assert len(d004)==80
    assert sha(R/'src/panel.json')==read(R/'src/decision.json')['abc']['k_table_sha256']
    baselines={v['root'] for v in read(R/'src/panel.json')['K']}
    prior=read(R/'jobs/abc_gate/result.json')
    baselines.update(map(fingerprint,prior.get('scenes',[])))
    old=set()
    for i in range(8):
        for label in LEVELS:
            name='new%02d_%s'%(i,label)
            root=F/'jobs'/name
            assert sha(root/'result.json')==read(F/'receipts'/(name+'.json'))['result_sha']
            meta=read(root/'result.json')['meta']
            assert meta['scene']==scene(SPLIT,i) and fingerprint(meta['scene'])==meta['root']
            old.add(meta['root'])
    assert len(old)==8
    fresh={i:scene(SPLIT,i) for i in INDEX}
    ids={i:fingerprint(s) for i,s in fresh.items()}
    new=set(ids.values())
    assert len(new)==8 and new.isdisjoint(d004|baselines|old)
    return fresh,dict(fingerprints=ids,physical_key=['side','goal','perturbation'],
                      D004_domain=len(d004),D004_reference=len(baselines),
                      previous_panel=len(old),new=len(new),intersection=[])


def registration(wave):
    assert wave['name']=='20transfer' and wave['decision']==sha(F/'src/decision.json')
    for p,h in wave['sources'].items():
        assert sha(F/'src'/p)==h,p
    tables={}
    keys=set()
    for i in INDEX:
        task=TASKS[i%4]
        for label in LEVELS:
            name='stage%02d_%s'%(i,label)
            for cut in ((False,True) if task.startswith('pull') else (False,)):
                job=('cut_' if cut else '')+name
                keys.add(job)
                spec=wave['tasks'][job]
                assert spec['source']==dict(index=i,load=label)
                assert spec['mode']=='full' and not spec.get('prefix_from')
                assert not spec.get('cutoff') and not spec.get('stop_tick')
                assert spec['worker'] in wave['sources']
                choices={item['id']:item for item in spec['candidates']}
                assert len(choices)==len(spec['candidates'])
                assert set(choices)==(set(METHODS) if cut else {'K','team'})
                if not cut: assert choices['K']==dict(id='K')
                for tag,params in choices.items():
                    assert params==tables.setdefault(task,{}).setdefault(tag,params),(job,tag,'varies with root or load')
    assert set(wave['tasks'])==keys
    # The registered method contains a single routing table, even on tasks
    # where some of its rows are inactive. Only the declared field is ablated.
    locked=tables['pull15']['team']
    assert set(locked)=={'id','pull15','pull25','push'} and locked['push']=='K'
    assert all(tables[t]['team']==locked for t in TASKS)
    for tag in METHODS:
        check=json.loads(json.dumps(locked))
        check['id']=tag
        for t in ('pull15','pull25'):
            if tag in ('clock','analytic'): check[t]['sense']=tag
            if tag in ('arm','no_leg'): check[t].update(height=0.,pitch=0.)
            if tag in ('arm','no_wheel'): check[t].update(vx=0.,wz=0.)
        assert check==tables['pull15'][tag]==tables['pull25'][tag],tag
    return tables


def authenticate(wave,digest,name,reference):
    d=F/'jobs'/name
    spec=wave['tasks'][name]
    issued=read(d/'issued.json')
    rec=read(F/'receipts'/(name+'.json'))
    assert rec['issued_sha']==sha(d/'issued.json') and rec['result_sha']==sha(d/'result.json')
    assert issued['wave_sha']==digest and issued['wave']==PLAN.name
    assert issued['sources']==wave['sources'] and issued['decision_sha']==wave['decision']
    assert issued['command'][-3:]==[str(F/'src'/spec['worker']),name,str(d)]
    assert read(d/'spec.json')==spec and issued['spec_sha']==sha(d/'spec.json')
    result=read(d/'result.json')
    meta=result['meta']
    assert meta==read(d/'native_plan.json') and meta['decision']==wave['decision']
    assert result['source']==meta['source']==spec['source']
    assert meta['scene']==reference and meta['root']==fingerprint(reference)
    assert meta['load']==spec['source']['load'] and meta['task']==TASKS[reference['draw_index']%4]
    assert meta['friction']==LEVELS[meta['load']] and meta['damping']==.3
    assert meta['arm']=='reference' and meta['scale']==1.
    assert result['mode']=='full' and not result['shared_steps'] and not result['shared']
    assert [r['id'] for r in result['rows']]==[v['id'] for v in spec['candidates']]
    assert rec['physics_steps']==sum(r['steps'] for r in result['rows'])
    return meta


def inspect(wave,name,tag):
    meta,r,a=load(name+':'+tag)
    cfg=next(x for x in wave['tasks'][name]['candidates'] if x['id']==tag)
    assert r['cfg']=={k:v for k,v in cfg.items() if k!='id'}
    assert r['mode']=='full' and r['from_zero'] and r['origin']==0 and r['physics_steps']==r['steps']
    assert (r['task'],r['root'],r['load'])==(meta['task'],meta['root'],meta['load'])
    current=cfg.get(r['task'],{})
    scored=grade(dict(r,cfg=current),a,r['task'])
    details=r['detail']
    adjustment=[]
    if current:
        assert details['sense']==current['sense']
        aux=a['aux']
        assert np.array_equal(a['low'][:,:2],aux[:,15:17])
        if tag in ('arm','no_leg'): assert not np.any(a['low'][:,:14])
        if tag in ('arm','no_wheel'): assert not np.any(aux[:,13:15])
        if r['task']=='pull15':
            for tick,window in ((12,5),(44,3)):
                indices=np.flatnonzero(aux[:,0]==tick)
                if not len(indices): continue
                assert len(indices)==1
                i=int(indices[0])
                assert same(aux[i-window:i,0],np.arange(tick-window,tick))
                adjustment.append([tick,float(np.median(aux[i-window:i,4]))])
            assert adjustment==details['adjust']
            def fade(v):
                x=max(0.,min(1.,v))
                return x**3*(10.+x*(-15.+6.*x))
            light=1.-fade((adjustment[0][1]-.5)/.65) if adjustment else 0.
            moderate=(1.-light)*(1.-fade((adjustment[1][1]-2.55)/.46)) if len(adjustment)>1 else 0.
            assert abs(light-details['light'])<1e-10 and abs(moderate-details['moderate'])<1e-10
            scored.update(adjustments=adjustment,light=light,moderate=moderate)
    else:
        assert details.get('sense')=='none' and not np.any(a['low'][:,:14])
    scored.update(from_zero=True,measurement=details.get('band_measurement'),
                  trigger=details.get('band_trigger'),terminal_deg=r['terminal_angle'],
                  minimum_arm_margin_rad=r['arm_margin'],minimum_leg_margin_rad=r['leg_margin'],
                  leg_delta_peak_rad=r['leg_delta_peak'],low_clip_ticks=r['low_clip_ticks'],
                  max_gate=details.get('max_gate'),sense=details.get('sense'))
    return scored,a


def compare(a,b):
    n=min(len(a['applied']),len(b['applied']))
    m=min(len(a['signals']),len(b['signals']))
    diff={}
    for name,sl in [('base',slice(0,2)),('arm',slice(2,8)),('jaw',slice(8,9))]:
        diff[name]=first(a['applied'][:,sl],b['applied'][:,sl])
    for name,sl in [('leg',slice(46,58)),('wheel',slice(58,62))]:
        diff[name]=first(a['low'][:,sl],b['low'][:,sl])
    command=min([n]+[x for x in diff.values() if x is not None])
    diff['drive_2ms']=first(a['drive'],b['drive'])
    diff['state']=first(a['qpos'],b['qpos'])
    # Permit changes can legitimately change how long the camera remains on.
    # Compare every exposure whose underlying physical state must be equal.
    count=min(len(a['image_sha']),len(b['image_sha']),command//5+1)
    assert same(a['image_sha'][:count],b['image_sha'][:count])
    assert same(a['exposure'][:count],b['exposure'][:count])
    for field in ('signals','wheel','drive','low','applied','sensor','qpos','qvel'):
        if field in ('signals','wheel','drive'): end=min(m,command*10)
        elif field in ('qpos','qvel'): end=command+1
        elif field=='sensor': end=min(n,command+1)
        else: end=command
        # Low-level requests can differ when both are clipped to the same command.
        x,y=a[field][:end],b[field][:end]
        if field=='low': x,y=x[:,46:],y[:,46:]
        assert same(x,y),(field,command)
    if command==n: assert len(a['signals'])==len(b['signals'])
    if diff['drive_2ms'] is not None: assert diff['drive_2ms']>=command*10
    return dict(changed=command<n,first=diff,prefix_decisions=command,prefix_steps=min(m,command*10),
                common_images=count,image_count_delta=len(b['image_sha'])-len(a['image_sha']),
                identical_physical_trace=command==n)


def totals(rows):
    raw=summary([dict(v,forward=v['team']) for v in rows])
    result={k.replace('forward','team'):v for k,v in raw.items()}
    result['control_only']=[v['key'] for v in rows if v['control']['full'] and not v['team']['full']]
    result['team_only']=[v['key'] for v in rows if v['team']['full'] and not v['control']['full']]
    result['new_violation_cases']=[v['key'] for v in rows if set(v['team']['violations'])-set(v['control']['violations'])]
    result['new_early_cases']=[v['key'] for v in rows if v['team']['early'] and not v['control']['early']]
    result['rescinded_early']=[v['key'] for v in rows if not v['team']['early'] and v['control']['early']]
    return result


def grouped(rows,field):
    return {k:totals([r for r in rows if r[field]==k]) for k in sorted({r[field] for r in rows})}


def audit(pin):
    fresh,disjoint=distinct()
    digest=sha(PLAN)
    assert digest==REGISTERED
    if pin: assert digest==pin
    wave=read(PLAN)
    tables=registration(wave)
    sealed={p.stem for p in (F/'receipts').glob('*.json')}
    pairs,ablation,missing,invalid=[],[],[],[]
    for i in INDEX:
        task=TASKS[i%4]
        for level in LEVELS:
            name='stage%02d_%s'%(i,level)
            cut='cut_'+name
            tags=METHODS if task.startswith('pull') else ()
            if name not in sealed:
                missing.append(name)
                missing.extend(cut+':'+tag for tag in tags)
                continue
            try:
                meta=authenticate(wave,digest,name,fresh[i])
                control,a=inspect(wave,name,'K')
                team,b=inspect(wave,name,'team')
                cmp=compare(a,b)
                if task.startswith('push'):
                    assert cmp['identical_physical_trace'] and control['events']==team['events']
                    assert all(same(a[k],b[k]) for k in a)
                info=dict(index=i,root=meta['root'],task=task,side=task[:-2],load=level)
                pairs.append(dict(info,key=name,control=control,team=team,comparison=cmp))
            except Exception as exc:
                invalid.append(dict(key=name,reason=repr(exc),line=last_line(exc)))
                missing.extend(cut+':'+tag for tag in tags)
                continue
            if not tags: continue
            if cut not in sealed:
                missing.extend(cut+':'+tag for tag in tags)
                continue
            try:
                assert authenticate(wave,digest,cut,fresh[i])==meta
            except Exception as exc:
                invalid.append(dict(key=cut,reason=repr(exc),line=last_line(exc)))
                missing.extend(cut+':'+tag for tag in tags)
                continue
            for tag in tags:
                try:
                    row,x=inspect(wave,cut,tag)
                    ablation.append(dict(info,key=cut,ablation=tag,control=row,team=team,
                                         comparison=compare(x,b),vs_K=compare(a,x)))
                except Exception as exc:
                    invalid.append(dict(key=cut+':'+tag,reason=repr(exc),line=last_line(exc)))
    complete=len(pairs)==24 and len(ablation)==60 and not invalid and not missing
    return dict(plan_sha=digest,verified_complete=complete,physical_steps_added=0,training_updates=0,
                disjoint=disjoint,method_table=tables,missing=missing,invalid=invalid,
                expected=dict(primary_pairs=24,roots=8,full_ablation_controls=60),
                primary=totals(pairs),by_task=grouped(pairs,'task'),by_side=grouped(pairs,'side'),
                by_load=grouped(pairs,'load'),by_index=grouped(pairs,'index'),
                ablation_vs_team=grouped(ablation,'ablation'),
                ablation_by_task={t:grouped([r for r in ablation if r['ablation']==t],'task') for t in METHODS},
                ablation_by_load={t:grouped([r for r in ablation if r['ablation']==t],'load') for t in METHODS},
                primary_rows=pairs,ablation_rows=ablation,
                definitions=dict(control='Original K in primary. Named ablation in each comparison vs team.',
                                 gains='E12 under team and not under control. Losses use the reverse pairing.',
                                 new_adverse='A new first-failure category. Earlier permits reported separately.',
                                 cameras='Actual RGBD hashes through common observed prefix, timestamps after each permit.',
                                 limitations='500 Hz yaw rate, stow posture and unexpected contacts rely on the hash-verified native judge.'))


if __name__=='__main__':
    assert __debug__
    cli=argparse.ArgumentParser()
    cli.add_argument('--roots-only',action='store_true')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--plan-sha')
    args=cli.parse_args()
    if args.roots_only:
        print(json.dumps(distinct()[1],allow_nan=False))
    else:
        data=audit(args.plan_sha)
        print(json.dumps(data,allow_nan=False))
        if data['invalid'] or (args.complete and not data['verified_complete']):sys.exit(1)
