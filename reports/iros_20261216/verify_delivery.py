"""D54 verification of the exact Git publication indexed by the operator. No network mutation."""
from pathlib import Path as P
import json,sys,hashlib,subprocess as sp,collections,numpy as np,io,os
state=json.loads(P('.publish/state.json').read_bytes())
head=state['verified']
assert not state['pending'] and head==state['head'] and state['count']==1069
cmd=['git','-C','.publish/factor.git']
env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL='')
root='reports/iros_20261216/factor/'
def git(*args):return sp.check_output(cmd+list(args),env=env)
def fetch(path):
    g.stdin.write((head+':'+path+'\n').encode())
    g.stdin.flush()
    k,t,n=g.stdout.readline().split()
    raw=g.stdout.read(int(n))
    assert t==b'blob' and g.stdout.read(1)==b'\n'
    assert hashlib.sha1(t+b' '+n+b'\0'+raw).hexdigest().encode()==k
    return raw
def read(path):
    data=fetch(root+path)
    assert data==P(path).read_bytes(),path
    return json.loads(data) if path.endswith('.json') else None
with sp.Popen(cmd+['cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE,env=env) as g:
    idx=json.loads(fetch(root+'index.json'))
    closed=read('delivery/closed.json')
    seen={}; total=0
    counts=collections.Counter();links=collections.Counter()
    assert len(idx['rows'])==1069 and len({a[0]for a in idx['rows']})==1069
    for uid,passed,err,n,snap,film,contact,stage,build in idx['rows']:
        r=read('receipts/'+uid+'.json')
        assert (uid,passed,err,n,build)==(r['id'],r['pass_strict'],r['failure'],r['steps'],r['build'])
        total+=n;counts[stage]+=1
        for loc,field in [(snap,'trace_sha'),(film,'physical_sha'),(contact,'contact_trace_sha')]:
            if loc is None:
                assert field=='contact_trace_sha' and r['open_steps']==0
                continue
            if loc not in seen:
                buf=fetch(loc)
                with np.load(io.BytesIO(buf),allow_pickle=False)as z:
                    value=z['x'].tobytes()+z['door'].tobytes() if field=='trace_sha' else z['sample'].tobytes()
                seen[loc]=hashlib.sha256(value).hexdigest()
                links[field]+=1
            assert seen[loc]==r[field],uid
    assert counts==closed['counts'] and total==closed['physics_steps']
    for path in ['delivery/load_report.json','delivery/load_report.md','delivery/load_cells.csv',
          'delivery/transfer.done.json','delivery/react.done.json','delivery/evidence.json','delivery/gate709.done.json',
          'result.html','followup.md','analysis.md','analysis.json','cells.csv']:
        read(path)
    commits=git('rev-list','--count',state['base']+'..'+head).strip()
    days=git('rev-list','--count',state['base']+'..'+head,'--','logs/daily/2026-12-16.md').strip()
    assert commits==days
    print(json.dumps(dict(commit=head,base=state['base'],commits=int(commits),with_daily=int(days),receipts=state['count'],
        indexed_arrays=len(idx['rows'])*3,unique_paths=len(seen),unique_arrays_by_type=links,
        physical_steps=total,stages=counts,matched=True),indent=1))
