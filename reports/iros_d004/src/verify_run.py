"""Independent final diagnostics from sealed artifacts only."""
from manager_v2 import S,J,R,put,sha,read,sys,Path,os,subprocess
key,d=sys.argv[1],Path(sys.argv[2])
assert d==J/key and not (d/'result.json').exists()
family,panel=key.split('-')
assert family=='verify'
if panel=='domain':
 scripts=[('domain_audit.py',[]),('domain_shift.py',[])]
elif panel=='abc':
 scripts=[('abc_diagnostics.py',['--complete'])]
else:
 scripts=[('force_sensitivity.py',[panel])]
evidence={}
for file,args in scripts:
 p=d/(Path(file).stem+'.json')
 with p.with_suffix('.tmp').open('wb') as f:
  subprocess.run([sys.executable,'-B',str(S/file),*args],stdout=f,check=True)
 p.with_suffix('.tmp').replace(p)
 data=read(p)
 assert data['physics_steps']==data['training_updates']==0
 evidence[p.name]=dict(sha256=sha(p),source=sha(S/file),args=args)
put(d/'result.json',dict(key=key,physics_steps=0,training_updates=0,evidence=evidence))
