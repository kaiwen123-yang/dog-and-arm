"""Audit the published raw directory independently via the GitHub Git data API."""
from pathlib import Path as P
from collections import Counter
from hashlib import sha1,sha256
from base64 import b64decode
import subprocess as sp,sys,json,time,os
os.chdir(P(__file__).parent)
def api(path):
    for n in range(3):
        try:return json.loads(sp.check_output(['gh','api','repos/kaiwen123-yang/dog-and-arm/'+path]))
        except sp.CalledProcessError:
            if n==2:raise
            time.sleep(4)
def blob(oid):
    r=api('git/blobs/'+oid)
    assert r['sha']==oid and r['encoding']=='base64'
    b=b64decode(r['content'])
    assert len(b)==r['size'] and sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==oid
    return b
def obj(b):return sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def inspect(head,final):
    assert len(head)==40 and int(head,16)
    root=api('git/commits/'+head)
    assert root['sha']==head
    t=root['tree']['sha']
    for k in ['reports','iros_20261216B','dynamic']:
        entries=api('git/trees/'+t)
        assert entries['sha']==t and not entries['truncated']
        t=next(x['sha']for x in entries['tree'] if x['path']==k and x['type']=='tree')
    sub=api('git/trees/'+t+'?recursive=1')
    assert not sub['truncated'] and sub['sha']==t
    tree={r['path']:r['sha'] for r in sub['tree']if r['type']=='blob'}
    body=blob(tree['index.json'])
    idx=json.loads(body)['rows']
    assert len(set(r[0]for r in idx))==len(idx)
    for x in idx:assert 'receipts/'+x[0]+'.json' in tree
    n={k:sum(path.startswith(k+'/')and path.endswith('.json') for path in tree)for k in
       ['receipts','extra/surge/receipts','extra/admittance_v2/receipts','extra/xy_panel/receipts',
        'extra/components/receipts','extra/substep/receipts','extra/handover/receipts']}
    assert n['receipts']==len(idx)
    ref=blob('12caa0db42c1a01d76a0b3369c22366b99d4806a')
    assert len(ref)==532
    same=[]
    for name in ['handover.checked.json','xy_panel.checked.json','components.checked.json','substep.checked.json',
        'close.checked.json','shock.checked.json','soften.checked.json','surge.checked.json','admittance_v2.checked.json',
        'second.done.json','monitor.done.json','registry.json']:
        path='delivery/'+name
        assert tree[path]==obj(P(name).read_bytes()),path
        same.append(path)
    if final:
        assert api('git/ref/heads/codex/iros-dynamic-20261216')['object']['sha']==head
        rec=json.loads(blob(tree['delivery/published.json']))
        assert rec==json.loads(P('readback.json').read_bytes()) and rec['final'] and rec['verified']
        assert len(root['parents'])==1 and root['parents'][0]['sha']==rec['commit']
        assert n['receipts']==882 and sum(n.values())==1180
        assert rec['total_records']==sum(n.values())+rec['prefix_and_close']+rec['extra']['dynamic_closure']==1394
        for path in ['analysis.md','analysis.json','cells.csv','result.html','extra/mechanism.md','extra/overview.md',
                     'delivery/closed.json','delivery/program.done.json','extra/summary_done.json']:
            assert tree[path]==obj(P(path.split('/')[-1]).read_bytes()),path
            same.append(path)
        assert len([p for p in tree if p.startswith('decisions/')and p.endswith('.npz')])==780
    result=dict(head=head,final=final,branch='codex/iros-dynamic-20261216',tree=t,blobs=len(tree),index_rows=len(idx),
        index_sha256=sha256(body).hexdigest(),checked_blobs=same,counters=n,historical_yaml_bytes=len(ref))
    print(head,t,len(tree),n,len(same))
    if final:P('remote.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':
    if len(sys.argv)==2:inspect(sys.argv[1],False)
    else:inspect(json.loads(P('acknowledged.json').read_bytes())['tip'],True)
