"""Only link complete, immutable close evidence to the shared incremental publisher."""
from pathlib import Path as P
import json,hashlib,os,time,re
root=P('/root/autodl-tmp/iros-dynamic-20261216')
base=root.parent/'iros-close-20261216'
assert root==P.cwd().resolve() and base==base.resolve() and __debug__
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def add(p):
    assert p.is_file() and p.resolve()==p and p.is_relative_to(base)
    name=p.relative_to(base).as_posix()
    assert re.fullmatch('[a-zA-Z0-9_./-]+',name) and p.stat().st_size<20000000
    dest=root/'close'/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        assert dest.samefile(p) or sha(dest)==sha(p),name
        return
    os.link(p,dest)
def sync():
    for k in ['run.sh','freeze.json']:
        if (base/k).exists():add(base/k)
    for p in (base/'src').glob('*.py'):add(p)
    n=0
    for p in sorted((base/'evidence').glob('*.json')):
        a=json.loads(p.read_bytes())
        if not isinstance(a,dict) or 'array' not in a or not a.get('array_sha'):continue
        f=base/'evidence'/a['array']
        assert f.is_file() and sha(f)==a['array_sha']
        add(f);add(p);n+=1
    return n
if __name__=='__main__':print('verified pairs',sync())
