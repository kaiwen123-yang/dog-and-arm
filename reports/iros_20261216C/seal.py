"""Check the acknowledged Git object graph against receipts and arrays. Final receipt is never self-referential."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path as P
import json,subprocess as sp,io,os,sys,re,hashlib,numpy as np
from preflight import key,read,sha
from report import put
spec=spec_from_file_location('pub','publish_remote.py');pub=module_from_spec(spec);spec.loader.exec_module(pub)
base=pub.BASE
state=read('.publish/state.json');head=state['verified']
partial='--partial' in sys.argv
def git(*args):
    return sp.check_output(pub.command(pub.DB,*args),env=dict(os.environ,GIT_ALLOW_PROTOCOL='',GIT_NO_LAZY_FETCH='1'))
def fetch(path):
    pipe.stdin.write((head+':'+path+'\n').encode());pipe.stdin.flush()
    oid,kind,n=pipe.stdout.readline().split()
    b=pipe.stdout.read(int(n))
    assert kind==b'blob'and pipe.stdout.read(1)==b'\n'and pub.oid(b)==oid.decode(),path
    return b
def get(name,same=True):
    b=fetch(pub.OUT+name)
    if same:assert b==P(name).read_bytes(),name
    return json.loads(b) if name.endswith('.json')else b
def day_count(commit):
    n=int(git('rev-list','--count',base+'..'+commit))
    assert n==int(git('rev-list','--count',base+'..'+commit,'--','logs/daily'))
    return n
if not partial:
    assert head==state['head']==pub.tip() and not state['pending']
# A finished physical marker can appear after the publisher enumerated its inputs.
# Request another collection before opening git cat-file if that snapshot predates the final marker.
if not partial:
    for item in ['delivery/final.json','analysis.json','analysis.md','cells.csv','src/seal.py']:
        tree=git('ls-tree','-r',head,'--',pub.OUT+item).split()
        if len(tree)<3 or tree[2].decode()!=pub.oid(P(item).read_bytes()):
            print('awaiting final report in the next incremental push',item,flush=True)
            sys.exit(0)
if not partial and P('delivery/published.json').exists():
    rec=read('delivery/published.json')
    assert rec['verified']and not rec['partial']
    changes=git('diff-tree','-r','--no-renames','--no-commit-id','--name-only',rec['commit'],head).decode().splitlines()
    assert git('rev-parse',head+'^').decode().strip()==rec['commit']
    out=pub.OUT+'delivery/published.json'
    assert out in changes and len(changes)==2 and any(re.fullmatch(r'logs/daily/\d{4}-\d\d-\d\d[.]md',p)for p in changes)
    assert git('show',head+':'+out)==P('delivery/published.json').read_bytes()
    put('acknowledged.json',dict(data=rec['commit'],head=head,n=rec['n'],steps=rec['steps'],commits=day_count(head),paths=changes,ok=True))
    print('Verified final data and receipt',head)
    sys.exit(0)
with sp.Popen(pub.command(pub.DB,'cat-file','--batch'),stdin=sp.PIPE,stdout=sp.PIPE,env=dict(os.environ,GIT_ALLOW_PROTOCOL='',GIT_NO_LAZY_FETCH='1'))as pipe:
    idx=get('index.json',False)['rows']
    assert len(idx)==len({r[0]for r in idx})
    cache={};phase={};steps=0;plans={};count=0;shared=0
    for uid,passed,failure,n,x,d,c,stage,version in idx:
        if stage not in plans:
            w=get('delivery/'+stage+'.plan.json')
            assert w['stage']==stage and w['build']==sha(json.dumps(w['sources'],sort_keys=True).encode())
            for src,h in w['sources'].items():assert sha(fetch(pub.OUT+src))==h and sha(P(src).read_bytes())==h
            plans[stage]={key(q):q for q in w['jobs']},w['build']
        r=get('receipts/'+uid+'.json')
        assert r['case']==plans[stage][0][uid] and r['build']==plans[stage][1]==version
        assert (r['id'],r['pass_strict'],r['failure'],r['steps'])==(uid,passed,failure,n)
        assert r['pass_strict']==(r['pass_p6']and r['arm_min_rad']>=0)
        assert sha(get('decisions/'+uid+'.npz'))==r['decision_sha']
        steps+=n;phase[stage]=phase.get(stage,0)+1
        for (folder,field),path in zip(pub.FIELDS,[x,d,c]):
            if path is None:
                assert folder=='contacts' and r['open_steps']==0 and r[field]==sha(b'')
                continue
            if path not in cache:
                pub.array_check(folder,fetch(path),r)
                cache[path]=r[field]
            assert cache[path]==r[field]
            if not path.startswith(pub.OUT):shared+=1
    close_steps=0
    files=git('ls-tree','-rz','--name-only',head,'--',pub.OUT+'extra/closing').decode().split('\0')
    if files[0]:
        reg=get('extra/closing/registry.json')
        checksum=sha(P('extra/closing/registry.json').read_bytes())
        for block in reg['blocks']:
            for j in block:
                name='extra/closing/fresh60_%d_%s_%s.json'%(j['root'],j['wave']['kind'],j['law'])
                if pub.OUT+name not in files:
                    assert partial
                    continue
                r=get(name)
                assert r['plan']==checksum and r['job']==j
                data=get('extra/closing/'+r['array'])
                assert sha(data)==r['array_sha']
                with np.load(io.BytesIO(data),allow_pickle=False)as z:
                    assert len(z['dense'])==len(z['external_Nm'])==r['steps']
                count+=1;close_steps+=r['steps']
    more=git('ls-tree','-rz','--name-only',head,'--',pub.OUT+'extra/relief').decode().split('\0')
    if more[0]:
        spec=get('extra/relief/registry.json')
        token=sha(P('extra/relief/registry.json').read_bytes())
        for j in spec['jobs']:
            name='extra/relief/fresh60_%d_%s_relief.json'%(j['root'],j['wave']['kind'])
            if pub.OUT+name not in more:
                assert partial
                continue
            r=get(name)
            assert r['job']==j and r['plan']==token
            assert sha(get('extra/relief/'+r['array']))==r['array_sha']
            q=get('extra/closing/'+P(r['reference']).stem+'.json')
            assert r['reference_sha']==q['array_sha']
            count+=1;close_steps+=r['steps']
    if not partial:
        meta=get('delivery/final.json')
        assert meta['n']==len(idx)+count and meta['receipts']==len(idx)==state['count'] and count==218
        assert meta['steps']==steps+close_steps
        assert {s:r['n']for s,r in meta['stages'].items()}==phase
        for p in ['analysis.md','analysis.json','cells.csv','delivery/phases.json','src/random_close.py','src/close_start.py','src/report.py','src/seal.py','src/closing_relief.py','publish.sh','monitor.sh','extra/closing/progress.json']:
            get(p)
        for p in sorted(P('delivery').glob('*.json')):get(str(p))
        assert get('analysis.json')['physical_complete']
        assert pub.tip()==head
    pipe.stdin.close()
r=dict(commit=head,commits=day_count(head),n=len(idx)+count,opening=len(idx),closing=count,steps=steps+close_steps,
       opening_steps=steps,closing_steps=close_steps,decisions=len(idx),unique_npz_index_paths=len(cache),
       reused_prior_references=shared,phases=phase,partial=partial,verified=True)
print(json.dumps(r,indent=1))
if not partial:put('delivery/published.json',r)
