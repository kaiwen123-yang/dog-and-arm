"""Compare how much a selector could recover with progressively more, sometimes unavailable, information."""
from pathlib import Path
import json,collections as C
root=Path(__file__).resolve().parent
z=json.loads((root/'native_receipts.json').read_bytes())
rows=[]
for batch in ('error','rzbias'):
 table={(a['i'],a['variant']):a for a in z[batch]['rows']}
 if batch=='error':FX=table
 else:RZ=table
assert set(FX)==set(RZ) and len(FX)==48
for (i,v),a in FX.items():
 b=RZ[i,v]
 assert a['parent']==b['parent'] and a['scene']==b['scene']
 rows.append(dict(i=i,variant=v,task=a['task'],axis=v[0],FX=int(a['full']),RZ=int(b['full'])))
def test(fields):
 def ident(x):return tuple(x[k] for k in fields)
 groups=C.defaultdict(list);correct=0;fx=0
 for x in rows:
  groups[ident(x)].append(x)
  other=[y for y in rows if y['i']!=x['i'] and ident(x)==ident(y)]
  use=sum(y['FX']-y['RZ']for y in other)>0
  correct+=x['FX'if use else 'RZ'];fx+=int(use)
 return dict(in_sample=sum(max(sum(q[k] for q in values)for k in ('FX','RZ'))for values in groups.values()),leave_one_root_out=correct,FX_selected=fx)
d={name:test(keys) for name,keys in [('constant',[]),('task',['task']),('bias_axis',['axis']),('signed_bias',['variant'])]}
d['individual_oracle']=sum(max(q['FX'],q['RZ'])for q in rows)
d['joint_failure']=sum(not(q['FX'] or q['RZ'])for q in rows)
assert d['individual_oracle']==35 and d['joint_failure']==13
print(d)
(root/'bias_choice.json').write_text(json.dumps(d,indent=2),encoding='utf8')
