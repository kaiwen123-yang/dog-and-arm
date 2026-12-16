"""Read-only D54 preflight and dependency resolver, no simulation or scheduler.
At the high-20261215 root: python -B preflight.py design.json
"""
from pathlib import Path
from hashlib import sha256
import json,sys,os
import numpy as np

def read(p):return json.loads(Path(p).read_bytes())
def sha(x):return sha256(x).hexdigest()
def key(c):return '-'.join([c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']])
def digest(c):return sha(json.dumps(c,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
def verified(root,r):
    for folder,fields,attr in [('films',['sample'],'physical_sha'),('snapshots',['x','door'],'trace_sha'),('contacts',['sample'],'contact_trace_sha')]:
        with np.load(root/folder/(r['id']+'.npz'),allow_pickle=False) as z:
            assert sha(b''.join(z[f].tobytes() for f in fields))==r[attr],r['id']
            if folder=='contacts':
                assert len(z['sample'])==r['open_steps']
                assert np.count_nonzero(z['sample'][:,7])==r['both_steps']
    assert r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)

def resolve(waves,committed,pause=False):
    """committed contains only previously revalidated IDs. No assumed success."""
    all_keys=[k for _,arr in waves for k in arr]
    if len(set(all_keys))!=len(all_keys) or not set(committed)<=set(all_keys):raise ValueError('foreign or duplicated ID')
    for j,(name,arr) in enumerate(waves):
        todo=[k for k in arr if k not in committed]
        if todo:
            if any(k in committed for _,later in waves[j+1:] for k in later):raise ValueError('out of order')
            return ('held' if pause else name),([] if pause else todo)
    return 'settled',[]

def verify(plan):
    root=Path.cwd()
    assert root==Path('/root/autodl-tmp/iros-high-20261215') and (root/'HOLD').is_file()
    assert plan['state']=='proposal_only' and plan['launched']==0
    assert sha(Path('delivery/balance_plan.json').read_bytes())==plan['base_sha256']
    original={key(c):c for block in read('delivery/balance_plan.json').values() for c in block}
    assert len(original)==56
    sources=read('delivery/held40.plan.json')['sources']
    assert sha(json.dumps(sources,sort_keys=True).encode())==plan['expected_build']
    for name,s in sources.items():assert sha(Path(name).read_bytes())==s,name
    shadow=Path('sources.sha256').read_text().splitlines()
    for line in shadow:
        h,p=line.split(None,1)
        assert sha((root/'shadow'/p).read_bytes())==h
    archived={}; ts=[]; sizes=[]
    for k,c in original.items():
        r=read(root/'receipts'/(k+'.json'))
        assert r['id']==k and r['case']==c and r['build']==plan['expected_build']
        verified(root,r)
        archived[k]=r['prefix']
        if c['balance']==.4:
            ts.append(r['runtime_s'])
            sizes.append(sum((root/f/(k+'.npz')).stat().st_size for f in ['films','snapshots','contacts']))
    jobs={}; used=set(); count={}
    for uid,cell in plan['cells'].items():
        base=original[cell['base']]
        assert set(cell['changes'])=={'wheels','posture','balance','group'}
        c=dict(base,**cell['changes'])
        assert key(c)==uid and digest(c)==cell['expected_input_sha256']
        assert c['profile']=='quiet' and not c['path'] and c['law']=='p6'
        assert c['balance'] in [0,.4] and (c['length'],c['task']) in [(.035,'push25'),(-.06,'pull60')]
        prev=cell['original']
        if prev:
            assert dict(original[prev],group=c['group'])==c and archived[prev]==archived[cell['base']]
            used.add(prev)
        else:
            jobs[uid]=c
            count[c['group']]=count.get(c['group'],0)+1
    assert len(used)==56 and len(jobs)==168 and len(ts)==44
    first=[k for k in jobs if plan['cells'][k]['base'] in plan['replay_checks']]
    rest=[k for k in jobs if k not in first]
    waves=[('replay',sorted(plan['replay_checks'])),('counterexamples',first),('regression',rest)]
    done=set()
    assert resolve(waves,done,True)==('held',[])
    for phase,items in waves:
        for i,k in enumerate(items):
            assert resolve(waves,done)==(phase,items[i:])
            done.add(k)
    assert resolve(waves,done)==('settled',[])
    for fake in [{'wrong'},set(rest[:1])]:
        try:resolve(waves,fake)
        except ValueError:pass
        else:raise RuntimeError('foreign or premature completion accepted')
    return dict(type='read_only',physics_started=0,training_started=0,source_files=len(sources),
        shadow_files=len(shadow),id_digest=sha(('\n'.join(sorted(jobs))+'\n').encode()),
        verified_prior=len(used),prior_arrays=len(used)*3,pending_dense=len(jobs),pending_by_cell=count,
        waves={n:len(x) for n,x in waves},unit_checks={'resume_points':len(done)+1,'pause':True,'foreign_or_order_rejected':2},
        timing_44=dict(sum_worker_s=sum(ts),median_worker_s=float(np.median(ts)),median_npz_bytes=float(np.median(sizes)),max_npz_bytes=max(sizes)))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    print(json.dumps(verify(read(sys.argv[1])),indent=2))
