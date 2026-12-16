"""Finalize reference integrity, no unlogged motion. Physical records only."""
from capture_close import *
from preflight import read
from collections import Counter
import numpy as np
assert read(base/'fresh.done.json')['held']==6
total=sync()
assert total==178,total
for pat in ('*.plan.json','*.done.json','*win.json','selected.json','signals.json','src/labels.png'):
    for p in base.glob(pat):add(p)
for p in (base/'signals').glob('*.json'):add(p)
n=0;steps=0;legs=set()
out=base/'evidence'
start={}
for p in sorted(out.glob('*_open.json')):
    r=read(p)
    assert r['case'] not in start
    start[r['case']]=r
    n+=1;steps+=r['steps'];legs.add(r['array_sha'])
    if r['ready']:
        with np.load(out/r['array'],allow_pickle=False)as z:
            assert hashlib.sha256(z['integration'].tobytes()).hexdigest()==r['integration_sha']
    else:assert not any(out.glob(r['case']+'_gate_*.json'))
assert len(start)==20
for p in sorted(out.glob('*.json')):
    r=read(p)
    if 'suffix_sha' not in r:continue
    assert r['open_to_close_prefix']==start[r['case']]['prefix_sha'] and r['integration_sha']==start[r['case']]['integration_sha']
    if r['full']:
        assert r['mode']!='free' and not r['reason'] and r['contact_work_J']>0 and len(r['events'])==8
    n+=1;steps+=r['steps'];legs.add(r['array_sha'])
assert n==total
report={}
for fresh in (False,True):
    panel={k:v for k,v in start.items() if k.startswith('fresh')==fresh}
    results={}
    for k,v in panel.items():
        a={'ready':v['ready'],'start_deg':v['angle_deg'],'failure':v.get('failure')}
        if v['ready']:
            for mode in ['return','station']:
                rec=read(out/(k+'_gate_'+mode+'.json'))
                a[mode]={f:rec[f] for f in ['full','strict','reason','peak_N','body_mm','end_deg','contact_work_J','mean_fx_N']}
            a['free_final_deg']=read(out/(k+'_free.json'))['end_deg']
        results[k]=a
    report['fresh'if fresh else 'seen']=dict(prefix=len(panel),ready=sum(r['ready']for r in panel.values()),
      full={m:sum(int(r['ready']and r[m]['full'])for r in results.values()) for m in ['station','return']},
      strict={m:sum(int(r['ready']and r[m]['strict'])for r in results.values()) for m in ['station','return']},cases=results)
assert report['fresh']['full']=={'station':0,'return':6} and report['seen']['full']=={'station':3,'return':12}
meta=dict(n=n,steps=steps,unique_npz=len(legs),prefixes=len(start),suffixes=n-len(start),report=report)
tmp=P('delivery/close.checked.part')
tmp.write_text(json.dumps(meta,indent=1));tmp.replace('delivery/close.checked.json')
print(n,steps,len(legs),report['fresh']['strict'],report['seen']['strict'])
