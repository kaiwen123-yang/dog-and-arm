import subprocess as sp,os,hashlib,sys,json,collections,pathlib as P,io
os.environ.update(GIT_NO_LAZY_FETCH='1',GIT_TERMINAL_PROMPT='0',GIT_OPTIONAL_LOCKS='0')
root=P.Path(__file__).parent
repo=sys.argv[1]
def git(*args):return sp.check_output(["git","-C",repo,"-c","core.quotepath=false",*args])
tips=[x.split()[0] for x in (root/'remote.tsv').read_text(encoding="utf-8-sig").splitlines()]
paths={p[0]:p[1] for x in git('rev-list','--objects','--missing=allow-any',*tips).decode().splitlines() if len(p:=x.split(' ',1))==2}
oids=git('rev-list','--objects','--missing=allow-any','--no-object-names',*tips).decode().splitlines()
oids+= [x[1:] for x in git('rev-list','--objects','--missing=print',*tips).decode().splitlines() if x.startswith('?')];oids=list(dict.fromkeys(oids))
remote="""cd /root/autodl-tmp/dog-and-arm-mm10-replan; GIT_NO_LAZY_FETCH=1 GIT_OPTIONAL_LOCKS=0 git cat-file --batch | /root/miniconda3/bin/python -c '
import sys,hashlib
f=sys.stdin.buffer
for l in iter(f.readline,b""):
 a=l.split()
 if len(a)==2:print(a[0].decode(),"missing");continue
 data=f.read(int(a[2]))
 assert f.read(1)==b"\\n" and hashlib.sha1(a[1]+b" "+a[2]+b"\\0"+data).hexdigest().encode()==a[0]
 print(l.strip().decode(),hashlib.sha256(data).hexdigest())
'"""
data={};missing=[]
def local(oids):
 with sp.Popen(['git','-C',repo,'cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE) as g:
  for k in oids:
   g.stdin.write((k+'\n').encode());g.stdin.flush()
   l=g.stdout.readline().split()
   if len(l)==2:missing.append(k);continue
   b=g.stdout.read(int(l[2]));assert g.stdout.read(1)==b'\n'
   assert hashlib.sha1(l[1]+b' '+l[2]+b'\0'+b).hexdigest()==k
   data[k]=[l[1].decode(),len(b),hashlib.sha256(b).hexdigest(),'pc']
  g.stdin.close()
local(oids)
print('local',len(data),'need',len(missing),flush=True)
for remote in [remote.replace("dog-and-arm-mm10-replan","iros-coord-20261214-2026/ledger.git"),remote]:
 if not missing:break
 out=sp.check_output(['ssh','d54',remote],input=('\n'.join(missing)+'\n').encode()).decode().splitlines()
 for line in out:
  a=line.split()
  if len(a)==4:data[a[0]]=[a[1],int(a[2]),a[3],'D54']
 missing=[k for k in missing if k not in data]
 print('still needed',len(missing),flush=True)
missing=[k for k in oids if k not in data]
(root/'need.tsv').write_text(''.join(f"{k}\t{paths.get(k,'')}\n" for k in missing),encoding='utf-8')
print('missing',len(missing),collections.Counter(P.Path(paths.get(k,'')).suffix for k in missing).most_common(10),flush=True)
(root/'coverage.json').write_text(json.dumps({k:v+[paths.get(k,'')] for k,v in data.items()},ensure_ascii=False),encoding="utf8")
print(collections.Counter(v[0] for v in data.values()),sum(v[1] for v in data.values()))



