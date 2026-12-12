"""Extend the independent read-only audit to a mixed plan with reused hold receipts."""
from pathlib import Path
from itertools import groupby
import json,argparse
from recovery_audit import read,sha,check,paired,audit


def mixed(folder,partial=False):
    folder=Path(folder)
    current=read(folder/'plan.json')
    reference=folder.parent/'rec220'
    initial=read(reference/'plan.json')
    baseline=sha(reference/'plan.json')
    assert current['hold_ref']==baseline
    assert current['scenes']==initial['scenes'] and current['phase']==initial['phase']
    assert current['source']==initial['source'] and current['mm10']==initial['mm10']
    result=audit(folder,partial)
    details=result['details']
    ready={}
    for k,j in current['jobs'].items():
        idx=j['scene'],j['fault'],j['load']
        ready.setdefault(idx,{})[j['mode']]=k
    pairs=[]
    for (scene,fault,load),ids in ready.items():
        if 'recover' not in ids or ids['recover'] not in details:
            continue
        if 'hold' in ids:
            if ids['hold'] not in details:
                continue
            name=ids['hold']
            old=check(folder/name,name,current['jobs'][name],sha(folder/'plan.json'))
            reused=False
        else:
            matches=[(k,j) for k,j in initial['jobs'].items() if
                     (j['scene'],j['fault'],j['load'],j['mode'])==(scene,fault,load,'hold')]
            assert len(matches)==1
            name,job=matches[0]
            old=check(reference/name,name,job,baseline)
            reused=True
        new=ids['recover']
        trial=check(folder/new,new,current['jobs'][new],sha(folder/'plan.json'))
        v=paired(old,trial)
        v.update(reused_hold=reused,hold_key=name,trial_key=new,scene=scene,fault=fault,
                 hold_E12=old[0]['full'],recover_E12=trial[0]['full'])
        pairs.append(v)
    if not partial:
        assert len(pairs)==len(ready)
    result['pairs']=pairs
    result['reused_holds']=sum(x['reused_hold'] for x in pairs)
    result['unique_complete_parents']=len({x['root'] for x in pairs})
    result['cohorts']=[]
    by=lambda x: ('natural' if x['fault'] is None else 'pulse_'+str(x['fault']))
    for name,group in groupby(sorted(pairs,key=by),key=by):
        rows=list(group)
        outcomes=[details[x['trial_key']] for x in rows]
        result['cohorts'].append(dict(condition=name,n=len(rows),
             hold_E12=sum(x['hold_E12'] for x in rows),recover_E12=sum(x['recover_E12'] for x in rows),
             rescued=sum(x['rescued'] for x in rows),degraded=sum(x['degraded'] for x in rows),
             recovered_E12=sum(x['retry'] is not None and x['full'] for x in outcomes),
             **{f:sum(x[f] is not None for x in outcomes) for f in
                ('trigger','start_return','cleared','remeasured','accepted','retry')}))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--partial',action='store_true')
    ap.add_argument('--brief',action='store_true')
    args=ap.parse_args()
    result=mixed(args.folder,args.partial)
    if args.brief:
        result.pop('details')
    print(json.dumps(result,allow_nan=False,default=lambda x:x.item()))
