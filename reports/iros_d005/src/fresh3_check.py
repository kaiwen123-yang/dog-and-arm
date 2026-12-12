"""Frozen 24refine full-episode audit. Read only, JSON to stdout.

Requires native5_check, fresh_check, fresh2_check and fresh2_precision.
No simulator, control calls, queue writes or episode generation.
"""
import argparse
import json
import sys
from unittest.mock import patch
import numpy as np
import fresh2_check as previous
from fresh2_precision import compare
from fresh2_check import (F,R,read,sha,scene,SPLIT,fingerprint,TASKS,LEVELS,
                          inspect,authenticate,same,last_line)


PLAN=F/'plans/24refine.json'
DIGEST='d9d3c0c756e096b8e323776cbdcf37c3311c361f53d3aec72e6c516f74f68e1a'
INDEX=range(16,24)


def identities():
    earlier,report=previous.distinct()
    prior=set()
    for i,s in earlier.items():
        for level in LEVELS:
            name='stage%02d_%s'%(i,level)
            d=F/'jobs'/name
            assert sha(d/'result.json')==read(F/'receipts'/(name+'.json'))['result_sha']
            meta=read(d/'result.json')['meta']
            assert meta['scene']==s and fingerprint(s)==meta['root']
            prior.add(meta['root'])
    assert len(prior)==8
    prior.update(fingerprint(scene(SPLIT,i)) for i in range(8))
    prior.update(read(R/'jobs/domain-train-pull15-00-nominal/domain_plan.json')['partitions'].values())
    prior.update(k['root'] for k in read(R/'src/panel.json')['K'])
    prior.update(map(fingerprint,read(R/'jobs/abc_gate/result.json').get('scenes',[])))
    fresh={i:scene(SPLIT,i) for i in INDEX}
    ids={i:fingerprint(v) for i,v in fresh.items()}
    assert len(set(ids.values()))==8 and prior.isdisjoint(ids.values())
    return fresh,dict(fingerprints=ids,previous_D005_panels=[8,8],D004_domain=report['D004_domain'],
                      D004_reference=report['D004_reference'],intersection=[])


def registration():
    assert sha(PLAN)==DIGEST and sha(previous.PLAN)==previous.REGISTERED
    wave=read(PLAN)
    assert wave['name']=='24refine' and wave['decision']==sha(F/'src/decision.json')
    for p,h in wave['sources'].items():
        assert sha(F/'src'/p)==h,p
    prior=read(previous.PLAN)['tasks']['stage08_lo']['candidates'][1]
    assert prior['id']=='team'
    prior['id']='refined'
    prior['pull15'].update(slope=.0015,after=25,max_xy=0)
    assert len(wave['tasks'])==24
    for i in INDEX:
        for level in LEVELS:
            name='phase%02d_%s'%(i,level)
            spec=wave['tasks'][name]
            assert spec['worker']=='catch_run.py' and spec['mode']=='full'
            assert spec['source']==dict(index=i,load=level)
            assert not spec.get('cutoff') and not spec.get('prefix_from') and not spec.get('stop_tick')
            assert spec['candidates']==[dict(id='K'),prior]
    return wave,prior


def ik_report(r):
    d=r['detail']
    assert d['route']=='normal' and d['admission_xy'] is None and d['sense']=='body5'
    transitions=d['transitions']
    counts=[z[1] for z in transitions]
    last_run=r['ikfail']-sum(counts)
    assert last_run>=0 and d['longest']==max([last_run,0]+counts)
    prev=-1
    for tick,count,delta in transitions:
        assert tick>prev and count>0 and tick-count>prev
        assert tick<r['decisions'] and np.isfinite(delta) and delta>=0
        prev=tick
    entries=[z for z in transitions if z[1]>=25]
    assert not d['catch_count'] or entries
    return dict(rejections=r['ikfail'],longest_rejection_run=d['longest'],
                unfinished_rejection_run=last_run,eligible_reentries=entries,
                slew_limited_ticks=d['catch_count'],route=d['route'])


def stats(rows):
    values=previous.totals([dict(v,team=v['refined']) for v in rows])
    return {k.replace('team','refined'):v for k,v in values.items()}


def grouped(rows,name):
    return {k:stats([r for r in rows if r[name]==k]) for k in sorted(set(r[name] for r in rows))}


def audit():
    assert __debug__
    wave,method=registration()
    fresh,disjoint=identities()
    sealed={p.stem for p in (F/'receipts').glob('*.json')}
    missing,invalid,rows=[],[],[]
    for i in INDEX:
        task=TASKS[i%4]
        for level in LEVELS:
            name='phase%02d_%s'%(i,level)
            if name not in sealed:
                missing.append(name)
                continue
            try:
                with patch.object(previous,'PLAN',PLAN):
                    meta=authenticate(wave,DIGEST,name,fresh[i])
                control,a=inspect(wave,name,'K')
                refined,b=inspect(wave,name,'refined')
                cmp=compare(a,b)
                if task.startswith('push'):
                    assert cmp['identical_physical_trace'] and all(same(a[k],b[k]) for k in a)
                if task=='pull15':
                    refined['ik']=ik_report(read(F/'jobs'/name/'refined/result.json'))
                rows.append(dict(key=name,index=i,task=task,side=task[:-2],load=level,
                                 root=meta['root'],control=control,refined=refined,comparison=cmp))
            except Exception as exc:
                invalid.append(dict(key=name,reason=repr(exc),line=last_line(exc)))
    usable=[v for v in rows if not v['control']['early'] and not v['refined']['early']]
    catch=[r['key'] for r in rows if r['refined'].get('ik',{}).get('slew_limited_ticks')]
    return dict(plan_sha=DIGEST,verified_complete=not missing and not invalid and len(rows)==24,
                previous_plan_sha=previous.REGISTERED,method=method,identities=disjoint,
                expected=dict(pairs=24,roots=8,full_episodes=48),primary=stats(rows),
                by_task=grouped(rows,'task'),by_side=grouped(rows,'side'),by_load=grouped(rows,'load'),
                by_index=grouped(rows,'index'),no_early_sensitivity=stats(usable),
                catch_active_cases=catch,primary_rows=rows,missing=missing,invalid=invalid,
                physical_steps_added=0,training_updates=0,
                definitions=dict(control='K from frame zero. Refined also starts from frame zero.',
                    costs='Losses compare E12. New adverse compares first-failure categories. Early permissions are separate.',
                    authority='Slew count and transitions come from solver logs. The native binary64 low16 requests and physical history establish actual command changes.',
                    limitations='No matched untreated solver for attribution of the slope effect. Substep yaw rate, stow and unexpected contacts rely on the original hash-checked judge.'))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--roots-only',action='store_true')
    args=cli.parse_args()
    if args.roots_only:
        print(json.dumps(identities()[1],allow_nan=False))
    else:
        report=audit()
        print(json.dumps(report,allow_nan=False))
        if report['invalid'] or (args.complete and not report['verified_complete']): sys.exit(1)
