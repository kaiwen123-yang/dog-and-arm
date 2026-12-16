"""D54 add-on studies, immutable links. Does not advance the simulator."""
from capture_close import base,add,sha,sync
from preflight import read,key,verified
from pathlib import Path as P
from collections import Counter
import numpy as np,os,json,sys
def dump(name,obj):
    p=P(name);tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False))
    tmp.replace(p)
def soften():
    src=base/'dynamic_close'
    spec=read(src/'soften.plan.json')
    assert sha(base/'src/soften.py')==spec['sha']
    add(src/'soften.plan.json')
    for k in ['soften.py','dynamic.py','dynamic_audit.py','recover_soften.py','soft_audit.py','ranges.py']:
        p=base/'src'/k
        if p.is_file():add(p)
    rows=[]
    for tag,level in spec['cases'].items():
        for label in spec['keys']:
            path=src/(label+'_'+tag+'.json')
            if not path.is_file():continue
            a=read(path)
            h=src/a['array']
            assert a['case']==label and a['level']==level and sha(h)==a['array_sha']
            b=read(src/(label+'_'+a['baseline']+'.json'))
            assert a['marks']['0']==b['marks']['0']
            if a['first_active']==None or a['first_active']>=10500:
                assert a['marks']['10500']==b['marks']['10500']
            ref=src/b['array'] if b['array'] else base/'evidence'/read(base/'evidence'/a['reference'])['array']
            assert ref.is_file()
            with np.load(h,allow_pickle=False)as z,np.load(ref,allow_pickle=False)as old:
                assert np.array_equal(z['observer'][:,0],np.arange(10,len(z['observer'])*10+1,10))
                if not a['observer_only']:
                    assert len(z['dense'])==a['steps']
                    if a['first_active'] is not None:
                        n=min(len(old['dense']),a['first_active'])
                        assert np.array_equal(z['dense'][:n],old['dense'][:n])
                else:assert a['suffix_sha']==b['suffix_sha']
            add(h);add(path)
            rows.append({k:a[k]for k in ('case','tag','level','steps','first_active','active_n','min_scale','peak_N','max_grip_mm','end_deg','full','strict','reason','same_as_baseline','survived_cut')})
        meta=src/(tag+'.verified.json')
        if meta.exists():add(meta)
    complete=(src/'soften.done.json').exists() and len(rows)==12
    if complete:add(src/'soften.done.json')
    dump('delivery/soften.checked.json',dict(complete=complete,n=len(rows),steps=sum(r['steps']for r in rows),cases=rows))
    return len(rows)
def separate(name):
    loc=P('extra')/name
    if not (loc/'done.json').exists():return 0
    meta=read(loc/'done.json')
    data=read(loc/'registry.json')
    jobs=data['jobs']
    if (loc/'transfer.json').exists():jobs+=read(loc/'transfer.json')
    assert len(jobs)==len(set(key(c)for c in jobs))==meta['n']
    for k,h in data['sources'].items():assert sha(P(k))==h
    rows=[]
    for c in jobs:
        k=key(c)
        r=read(loc/'receipts'/(k+'.json'))
        assert r['case']==c and r['build']==data['build']
        verified(loc,r)
        assert sha(loc/'decisions'/(k+'.npz'))==r['decision_sha']
        rows.append(dict(id=k,steps=r['steps'],full=r['pass_strict'],off=r['off_fingers'],failure=r['failure'],
            end_deg=r['door_deg'],peak_N=r['peak_N'],gap_mm=r['tcp_mm'],digest=r['digest'],peak_shift=r.get('max_follow_xy_mm'),first=r['surge']['first']))
    dump('delivery/'+name+'.checked.json',dict(n=len(rows),steps=meta['steps'],cases=rows))
    return len(rows)
if __name__=='__main__':
    print('pre-close',sync(),'soften',soften(),'surge',separate('surge'),'2D',separate('admittance_v2'))
