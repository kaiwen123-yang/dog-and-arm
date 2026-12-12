"""D005 separate full-episode 25ablation audit, compared to frozen 24refine.

No control, training, physics or file writes. Use --complete to require all
five alternatives at all 12 pull conditions. Missing and invalid stay distinct.
"""
import argparse
import json
import sys
from unittest.mock import patch

import numpy as np
import fresh2_check as shared
import fresh3_check as parent
from fresh3_check import (F,read,sha,LEVELS,TASKS,inspect,authenticate,same,compare,
                          last_line,stats,grouped)


PLAN=F/'plans/25ablation.json'
DIGEST='b974f1fcd79b0b8f07300f55130b4d3330521f5c78a74b98fb580db357307dab'
INDEX=(16,17,20,21)
METHODS=('clock','analytic','arm','no_leg','no_wheel')


def alternative(method,tag):
    x=json.loads(json.dumps(method))
    x['id']=tag
    for task in ('pull15','pull25'):
        if tag in ('clock','analytic'):
            x[task]['sense']=tag
        if tag in ('arm','no_leg'):
            x[task].update(height=0.,pitch=0.)
        if tag in ('arm','no_wheel'):
            x[task].update(vx=0.,wz=0.)
    return x


def register(wave,prior,method):
    assert wave['name']=='25ablation' and wave['decision']==prior['decision']==sha(F/'src/decision.json')
    for file,digest in wave['sources'].items():
        assert sha(F/'src'/file)==digest,file
    for file,digest in prior['sources'].items():
        assert wave['sources'].get(file)==digest,file
    assert len(wave['tasks'])==12
    expected={tag:alternative(method,tag) for tag in METHODS}
    for index in INDEX:
        for level in LEVELS:
            name='phase%02d_%s'%(index,level)
            task=wave['tasks']['cut_'+name]
            assert task['source']==prior['tasks'][name]['source']==dict(index=index,load=level)
            assert task['worker']=='catch_run.py' and task['mode']=='full'
            assert not task.get('prefix_from') and not task.get('stop_tick') and not task.get('cutoff')
            assert len(task['candidates'])==len(METHODS)
            assert {x['id']:x for x in task['candidates']}==expected
    return expected


def read_pair(wave,digest,name,scene,plan):
    with patch.object(shared,'PLAN',plan):
        return authenticate(wave,digest,name,scene)


def solver_log(r,tag):
    # The parent audit fixes the estimator to body5. Here the estimator is
    # explicitly ablated, while the IK transition rule stays fixed.
    d=r['detail']
    assert d['route']=='normal' and d['admission_xy'] is None
    assert d['sense']==(tag if tag in ('clock','analytic') else 'body5')
    runs=d['transitions']
    trailing=r['ikfail']-sum(n for _,n,_ in runs)
    assert trailing>=0 and d['longest']==max([trailing]+[n for _,n,_ in runs])
    last=-1
    entries=[]
    for tick,count,delta in runs:
        assert 0<count and last<tick-count<tick<r['decisions'] and np.isfinite(delta) and delta>=0
        if count>=25: entries.append([tick,count,delta])
        last=tick
    assert entries or not d['catch_count']
    return dict(rejections=r['ikfail'],longest_rejection_run=d['longest'],
                unfinished_rejection_run=trailing,eligible_reentries=entries,
                slew_limited_ticks=d['catch_count'],route=d['route'])


def report_one(wave,name,tag,task):
    row,a=inspect(wave,name,tag)
    if task=='pull15' and tag!='K':
        row['ik']=solver_log(read(F/'jobs'/name/tag/'result.json'),tag)
    if tag in ('arm','no_leg','K'):
        assert not np.any(a['low'][:,:14])
    if tag in ('arm','no_wheel','K'):
        assert not np.any(a['aux'][:,13:15])
    if tag=='clock':
        assert row['sense']=='clock'
    if tag=='analytic':
        assert row['sense']=='analytic'
    return row,a


def audit(pin=None):
    assert __debug__
    prior,method=parent.registration()
    fresh,disjoint=parent.identities()
    digest=sha(PLAN)
    assert digest==DIGEST
    if pin: assert digest==pin
    wave=read(PLAN)
    alternatives=register(wave,prior,method)
    sealed={p.stem for p in (F/'receipts').glob('*.json')}
    missing,invalid,rows,base=[],[],[],[]
    paid=0
    for i in INDEX:
        task=TASKS[i%4]
        for level in LEVELS:
            name='phase%02d_%s'%(i,level)
            cut='cut_'+name
            if name not in sealed:
                missing.append(name)
                missing.extend(cut+':'+tag for tag in METHODS)
                continue
            try:
                meta=read_pair(prior,parent.DIGEST,name,fresh[i],parent.PLAN)
                k,a=report_one(prior,name,'K',task)
                refined,b=report_one(prior,name,'refined',task)
                info=dict(index=i,task=task,side='pull',load=level,root=meta['root'])
                base.append(dict(info,key=name,control=k,refined=refined,comparison=compare(a,b)))
            except Exception as exc:
                invalid.append(dict(key=name,reason=repr(exc),line=last_line(exc)))
                missing.extend(cut+':'+tag for tag in METHODS)
                continue
            if cut not in sealed:
                missing.extend(cut+':'+tag for tag in METHODS)
                continue
            try:
                assert read_pair(wave,digest,cut,fresh[i],PLAN)==meta
            except Exception as exc:
                invalid.append(dict(key=cut,reason=repr(exc),line=last_line(exc)))
                missing.extend(cut+':'+tag for tag in METHODS)
                continue
            for tag in METHODS:
                try:
                    row,x=report_one(wave,cut,tag,task)
                    vsK=compare(a,x)
                    vsRefined=compare(x,b)
                    assert row['permit']==k['permit']==refined['permit']
                    assert row['early']==k['early']==refined['early']
                    assert same(x['image_sha'],b['image_sha']) and same(b['image_sha'],a['image_sha'])
                    assert same(x['exposure'],b['exposure']) and same(b['exposure'],a['exposure'])
                    # Distinguish estimates that change from actual commands that change.
                    minimum=min(len(x['aux']),len(b['aux']))
                    force=np.flatnonzero(x['aux'][:minimum,4]!=b['aux'][:minimum,4])
                    first=int(force[0]) if len(force) else None
                    if tag in ('clock','analytic') and vsRefined['changed']:
                        assert first is not None and first<=vsRefined['prefix_decisions']
                    rows.append(dict(info,key=cut,ablation=tag,control=row,refined=refined,
                                comparison=vsRefined,vs_K=vsK,first_tangent_estimate_difference=first))
                    paid+=row['steps']
                except Exception as exc:
                    invalid.append(dict(key=cut+':'+tag,reason=repr(exc),line=last_line(exc)))
    complete=not missing and not invalid and len(rows)==60 and len(base)==12
    same_outcome={tag:[v['key'] for v in rows if v['ablation']==tag and
                  v['control']['full']==v['refined']['full'] and v['comparison']['changed']] for tag in METHODS}
    return dict(plan_sha=digest,parent_plan_sha=parent.DIGEST,verified_complete=complete,
                method_table=alternatives,identities=disjoint,
                physical_steps_added=0,training_updates=0,verified_ablation_steps=paid,
                expected=dict(independent_pull_roots=4,pull_conditions=12,full_ablations=60),
                missing=missing,invalid=invalid,primary_pull=stats(base),
                ablation_vs_refined=grouped(rows,'ablation'),
                ablation_by_task={t:grouped([v for v in rows if v['ablation']==t],'task') for t in METHODS},
                ablation_by_load={t:grouped([v for v in rows if v['ablation']==t],'load') for t in METHODS},
                changed_command_same_E12=same_outcome,primary_rows=base,ablation_rows=rows,
                definitions=dict(control='K in primary. Named alternative in comparisons to refined.',
                     gains='Refined reaches E12 when the comparator fails. Losses are the reverse.',
                     precision='Clipped binary64 low16 targets, logged binary32 upper requests and exact prefix arrays.',
                     limits='These are full matched development controls, not extra independent roots. The IK re-entry report comes from solver logs.'))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--plan-sha')
    args=cli.parse_args()
    data=audit(args.plan_sha)
    print(json.dumps(data,allow_nan=False))
    if data['invalid'] or (args.complete and not data['verified_complete']):sys.exit(1)
