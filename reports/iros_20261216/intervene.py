"""D54, bounded companion queue. A private lock, separate status, task namespace and atomic receipts."""
import factor as f
from reseat import Reseat
from pathlib import Path as P
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import json,fcntl
FILES=f.sources+['src/reseat.py','src/intervene.py']
old=f.old
source={r['env']['slot']:r for block in f.read(old/'delivery/balance_plan.json').values() for r in block if r['task']=='pull60' and r['balance']==.4}
def proposal(i,law):
    return dict(source[i],group='hand'+law,intervention=law)
def check(r):
    i=r['env']
    orig=f.history(f.key(source[i]))
    f.same(r,orig,['initial','opening','prefix','task','profile'])
    assert r['case']['balance']==.4 and r['applied_peak_Nm']==0
    if r['case']['intervention']=='base':
        f.same(r,orig,['digest','physical_sha','trace_sha','contact_trace_sha','failure','pass_strict','steps'])
base_save=f.save
def publish(path,obj):
    if str(path)=='status.json':path='hand-status.json'
    return base_save(path,obj)
real_limit=f.limit
def companion_limit(prev,active):
    cur,res=real_limit(prev,active)
    res['cap']=min(res['cap'],5)
    if res['pressure'][0]>3:res['cap']=min(res['cap'],2)
    return cur,res
def cap_pool(*a,**k):
    return ProcessPoolExecutor(**dict(k,max_workers=5))
def summary(rows):
    return {k:dict(mode=r['case']['intervention'],root=r['env'],pass_full=bool(r['pass_strict']),
        pass_both=bool(r['pass_strict'] and r['both_steps']==r['open_steps']),failure=r['failure'],
        dropped=r['open_steps']-r['both_steps'],end=r['door_deg'],sec=r['open_steps']*.002,
        max_N=r['peak_N'],gap_mm=r['tcp_mm'],actions={j:y['peak_mm'] for j,y in r['reseat']['actions'].items()})
        for k,r in rows.items()}
if __name__=='__main__':
    with P('hand.lock').open('a') as own,patch.object(f,'save',publish),patch.object(f,'limit',companion_limit),patch.object(f,'ProcessPoolExecutor',cap_pool):
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.boot(Reseat)
        critical=[403,411,93,510]
        # Balanced ablation of the three interventions across the four recalcitrant conditions.
        groups={'handbase':[proposal(i,'base')for i in critical],
                'handprobe':[proposal(i,law) for law in ['combined','finish','depth','relief','reserve'] for i in critical],
                'handtransfer':[proposal(i,'combined')for i in sorted(source) if i not in critical]}
        assert len(source)==43 and len(set(f.key(c) for a in groups.values()for c in a))==63
        spec=P('delivery/hand-inputs.json')
        if spec.exists():assert f.read(spec)==groups
        else:base_save(spec,groups)
        for stage,arr in groups.items():
            rows=f.wave(stage,arr,FILES,check)
            base_save('delivery/'+stage+'.results.json',summary(rows))
        base_save('delivery/hand.done.json',dict(at=f.now(),n=63,training=0,stage='verified'))
