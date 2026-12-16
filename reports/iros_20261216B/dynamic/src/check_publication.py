"""Read back one published commit, including all raw NPZ references.
The partial mode operates only on the acknowledged Git history, not on running jobs."""
from pathlib import Path as P
from hashlib import sha1,sha256
import collections,json,numpy as np,io,os,sys,subprocess as sp
from importlib.util import module_from_spec,spec_from_file_location
mod=spec_from_file_location('writer',P('publish_remote.py'))
pub=module_from_spec(mod);mod.loader.exec_module(pub)
def read(k):return json.loads(P(k).read_bytes())
final='--final' in sys.argv
s=read('.publish/state.json')
head=s['verified']
assert head and len(head)==40
if final:assert pub.tip()==head==s['head'] and not s['pending'] and s['count']==882
def git(*args):return sp.check_output(pub.command(pub.DB,*args),env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL=''))
def fetch(path):
    pipe.stdin.write((head+':'+path+'\n').encode());pipe.stdin.flush()
    parts=pipe.stdout.readline().split()
    assert len(parts)==3,path
    h,kind,n=parts
    buf=pipe.stdout.read(int(n))
    assert kind==b'blob' and pipe.stdout.read(1)==b'\n'
    assert sha1(b'blob '+n+b'\0'+buf).hexdigest().encode()==h
    return buf
def file(path,match=True):
    b=fetch(pub.OUT+path)
    if match:assert b==P(path).read_bytes(),path
    return json.loads(b) if path.endswith('.json') else b
seen={};stages=collections.Counter();decisions=0;steps=0;close_files=0;close_steps=0
with sp.Popen(pub.command(pub.DB,'cat-file','--batch'),env=dict(os.environ,GIT_ALLOW_PROTOCOL='',GIT_NO_LAZY_FETCH='1'),
              stdin=sp.PIPE,stdout=sp.PIPE) as pipe:
    idx=file('index.json',False)['rows']
    assert len({r[0]for r in idx})==len(idx)
    for uid,ok,err,n,snap,film,pads,stage,version in idx:
        r=file('receipts/'+uid+'.json')
        assert (uid,ok,err,n,version)==(r['id'],r['pass_strict'],r['failure'],r['steps'],r['build'])
        steps+=n;stages[stage]+=1
        if 'decision_sha' in r:
            assert sha256(file('decisions/'+uid+'.npz')).hexdigest()==r['decision_sha']
            decisions+=1
        for loc,field in [(snap,'trace_sha'),(film,'physical_sha'),(pads,'contact_trace_sha')]:
            if loc is None:
                assert field=='contact_trace_sha' and r['open_steps']==0
                continue
            if loc not in seen:
                with np.load(io.BytesIO(fetch(loc)),allow_pickle=False) as z:
                    v=z['x'].tobytes()+z['door'].tobytes() if field=='trace_sha' else z['sample'].tobytes()
                seen[loc]=sha256(v).hexdigest()
            assert seen[loc]==r[field]
    entries=git('ls-tree','-rz','--name-only',head,'--',pub.OUT+'close/evidence/').decode().strip('\0').split('\0')
    for name in entries:
        if name.endswith('.json'):
            r=file(name[len(pub.OUT):])
            if 'array_sha' not in r:continue
            a='close/evidence/'+r['array']
            if a not in seen:seen[a]=sha256(file(a)).hexdigest()
            assert seen[a]==r['array_sha']
            close_files+=1;close_steps+=r['steps']
    if final:
        info=file('delivery/closed.json')
        assert info['n']==len(idx)==882 and info['steps']==steps and info['decisions']==decisions
        assert info['closing']['n']==close_files and info['closing']['steps']==close_steps
        for path in ['analysis.md','analysis.json','cells.csv','result.html','extra/hand_report.md','extra/hand_report.json',
                     'delivery/monitor.done.json','delivery/second.done.json','delivery/program.done.json']:
            file(path)
        assert pub.tip()==head
commits=int(git('rev-list','--count',s['base']+'..'+head))
assert int(git('rev-list','--count',s['base']+'..'+head,'--','logs/daily'))==commits
print(json.dumps(dict(commit=head,commits=commits,new_openings=len(idx),open_steps_all=steps,
    prefix_and_close=close_files,close_steps_all=close_steps,unique_raw_paths=len(seen),decision_logs=decisions,
    stages=stages,final=final,verified=True),indent=1))
