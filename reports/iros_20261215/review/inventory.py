import sys,os,json,hashlib,subprocess as sp,collections as C
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
def git(*args):return sp.check_output(['git','-C',sys.argv[1],*args])
refs={s.split()[1]:s.split()[0] for s in P('remote.tsv').read_text(encoding='utf-8-sig').splitlines()}
ids={k.lstrip('?') for k in git('rev-list','--objects','--missing=print','--no-object-names',*refs.values()).decode().splitlines()}
cov=json.loads(P('coverage.json').read_bytes())
assert ids==set(cov)
paths=set();sizes={};vid=set();ext=C.Counter()
for ref,h in refs.items():
 rows=[line.split('\t',1) for line in git('-c','core.quotepath=false','ls-tree','-rz',h).decode().strip('\0').split('\0')]
 objs={i.split()[2] for i,k in rows}
 sizes[ref]=[h,len(rows),len(objs),sum(cov[o][1] for o in objs)]
 for i,k in rows:
  o=i.split()[2]; paths.add((k,o))
  if k.lower().endswith('.mp4'):vid.add(cov[o][2])
rels={}
for i in ('476503110','479398782'):
 b=P(i+'.tsv').read_text(encoding='utf-8-sig').splitlines()
 a=[l.split('\t') for l in b]
 assert all(v[4]=='uploaded' and v[3].startswith('sha256:') and len(v[3])==71 and int(v[2])>0 for v in a)
 assert len(set(v[1] for v in a))==len(a)
 rels[i]=[len(a),sum(int(v[2]) for v in a),hashlib.sha256(('\n'.join(sorted(b))+'\n').encode()).hexdigest()]
d=dict(refs=sizes,objects=len(ids),counts=C.Counter(v[0] for v in cov.values()),source=C.Counter(v[3] for v in cov.values()),uncompressed=sum(v[1] for v in cov.values()),sha256=hashlib.sha256(''.join(k+' '+cov[k][2]+'\n' for k in sorted(ids)).encode()).hexdigest(),path_oid=len(paths),blobs=len(set(h for k,h in paths)),videos=len(vid),ext=C.Counter(P(k).suffix for k,o in paths).most_common(15),releases=rels)
P('inventory.json').write_text(json.dumps(d,indent=1))
print({k:v for k,v in d.items() if k!='refs'})

