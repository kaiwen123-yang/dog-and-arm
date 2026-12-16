"""Compare the immutable D54 data snapshot to GitHub trees through its Git data API."""
import os,json,subprocess as sp,hashlib,base64,sys
from pathlib import Path as P
os.chdir(P(__file__).parent)
def api(path):return json.loads(sp.check_output(['gh','api','repos/kaiwen123-yang/dog-and-arm/'+path]))
def oid(data):return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def blob(sha):
    q=api('git/blobs/'+sha)
    data=base64.b64decode(q['content'])
    assert q['sha']==sha==oid(data)
    return json.loads(data)
r=json.loads(P(sys.argv[1]if len(sys.argv)>1 else'delivery/published.json').read_bytes())
head=r['commit']
q=api('git/commits/'+head)
assert q['sha']==head
key=q['tree']['sha']
for k in ['reports','iros_20261216C','progress']:
    t=api('git/trees/'+key)
    assert not t['truncated']
    key=next(e['sha']for e in t['tree']if e['path']==k)
t=api('git/trees/'+key+'?recursive=1')
assert not t['truncated']
files={a['path']:a['sha']for a in t['tree']if a['type']=='blob'}
raw=blob(files['index.json'])['rows']
assert len(raw)==len({e[0] for e in raw})==r['opening']
for e in raw:
    assert 'receipts/'+e[0]+'.json'in files and 'decisions/'+e[0]+'.npz'in files
    for k in e[4:7]:
        if k and k.startswith('reports/iros_20261216C/progress/'):assert k.split('/',3)[3]in files
extra=[k for k in files if k.startswith(('extra/closing/fresh','extra/relief/fresh')) and k.endswith('.json')]
assert len(extra)==r['closing']and len(extra)+len(raw)==r['n']
matched=[]
required=[]
if not r['partial']:
    ack=json.loads(P('acknowledged.json').read_bytes())
    assert ack['data']==head and ack['ok'] and ack['n']==r['n'] and ack['steps']==r['steps']
    tip=api('git/ref/heads/codex/iros-progress-20261216')['object']['sha']
    assert tip==ack['head']
    end=api('git/commits/'+tip)
    assert len(end['parents'])==1 and end['parents'][0]['sha']==head
    rec=api('contents/reports/iros_20261216C/progress/delivery/published.json?ref='+tip)
    assert blob(rec['sha'])==r
    required=['analysis.md','analysis.json','cells.csv','delivery/final.json','delivery/extra.done.json','delivery/noInterp.done.json',
        'delivery/clamp.done.json','delivery/mix.done.json','delivery/split.done.json','delivery/body.done.json','src/report.py','src/seal.py']
for k in required+['src/progress.py','src/gate_motion.py','src/shear.py','src/integrated.py','src/random_close.py','src/closing_relief.py','src/decompose.py',
          'delivery/shear.done.json','delivery/admit.done.json','delivery/closing.done.json','delivery/relief.done.json']:
    assert files[k]==oid(P(k.split('/')[-1]).read_bytes()),k
    matched.append(k)
print(head,len(raw),len(extra),len(files),len(matched))
P('remote.json').write_text(json.dumps(dict(snapshot=head,tree=key,complete_tree=True,files=len(files),opening=len(raw),closing=len(extra),matched=matched),indent=1)+'\n')
