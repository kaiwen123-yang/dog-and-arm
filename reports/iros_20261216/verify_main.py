"""Validate report links, data files and remote Git IDs against the published main tree."""
from pathlib import Path as P
import json,hashlib,os,sys,re,posixpath,subprocess as sp
os.chdir(P(__file__).parent)
ref=P('head').read_text().strip()
def git(*args):return sp.check_output(['git','-C',sys.argv[1],*args])
def gh(x):return json.loads(sp.check_output(['gh','api','repos/kaiwen123-yang/dog-and-arm/'+x]))
assert gh('git/ref/heads/main')['object']['sha']==ref
assert gh('git/commits/'+ref)['tree']['sha']==git('rev-parse',ref+'^{tree}').decode().strip()
report='reports/iros_20261216'
oid=git('rev-parse',ref+':'+report).decode().strip()
tree=gh('git/trees/'+oid+'?recursive=1')
assert tree['sha']==oid and not tree['truncated']
paths=set(git('ls-tree','-rtz','--name-only',ref).decode().split('\0'))
count=0;links=0
for r in tree['tree']:
    if r['type']!='blob':continue
    p=P(r['path'])
    raw=p.read_bytes()
    count+=1
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==r['sha'],p
    if p.suffix=='.json':json.loads(raw)
    if p.suffix=='.py':compile(raw,str(p),'exec')
    if p.suffix=='.md':
        for u in re.findall(r'\]\(([^)]+)\)',raw.decode()):
            if ':' in u:continue
            q=posixpath.normpath(posixpath.join(report,p.parent.as_posix(),u.split('#')[0]))
            assert q in paths,(q,p)
            links+=1
for name in ('CURRENT_RESEARCH.md','README.md','AGENTS.md','PROJECT_STATE.md','prompts/NEXT_RUN.txt'):
    assert git('show',ref+':'+name)==(P('ROOT')/name).read_bytes()
for r in ['codex/iros-factor-20261216','main']:
    print(r,gh('git/ref/heads/'+r)['object']['sha'])
ed='0eb31f47..'+ref
c=git('rev-list','--count',ed)
assert c==git('rev-list','--count',ed,'--','logs/daily/2026-12-16.md')
print(dict(commits=int(c),files=count,links=links))
