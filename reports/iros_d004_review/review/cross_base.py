"""Build a non-dispatched mid-band supplement, keeping all original scenario parameters."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,sys
D=Path(__file__).resolve().parent
def build(src):
 assert hashlib.sha256(src.read_bytes()).hexdigest()=='2770ae096e6303f6fdce3bbfbeb8dfe7adacd69a6e88d763bf3c5d98cfb0f96d'
 allrows=list(csv.DictReader(src.open(encoding='utf-8-sig')))
 rows=[r for r in allrows if r['split']=='shift_dev' and r['arm_profile'] in ('reference','low_outboard_brake') and r['load']=='mid']
 assert len(rows)==128
 modes=['settled','approach_brake','turn_settle','move_then_brace']
 roots=defaultdict(list)
 for r in rows:roots[r['root']].append(r)
 assert len(roots)==32
 grouped=defaultdict(list)
 for root,z in roots.items():
  assert len(z)==4 and len({(t['arm_profile'],t['shift']) for t in z})==4
  arm=z[0]['task'];shift,=set(t['shift']for t in z)-{'within'}
  grouped[arm,shift].append(root)
 out=[]
 for pair,keys in sorted(grouped.items()):
  assert len(keys)==2
  prev={roots[k][0]['base_profile']for k in keys}
  add=sorted(set(modes)-prev)
  assert len(add)==2
  # Give every task x shift family all four base profiles with two roots.
  for k,a in zip(sorted(keys),add):
   for r in roots[k]:
    alt=dict(r,base_profile=a)
    assert alt not in allrows
    assert [p for p in r if r[p]!=alt[p]]==['base_profile']
    out.append(dict(alt,paired_original_base=r['base_profile'],parent_shift=pair[1],intent='matched_sensitivity_only_no_dispatch'))
 assert len(out)==128 and len({(r['root'],r['shift'],r['arm_profile'],r['base_profile']) for r in out})==128
 combined=Counter((r['task'],r['shift'],r['base_profile']) for r in rows+out if r['shift']!='within')
 assert len(combined)==64 and set(combined.values())=={2}
 return out
if __name__=='__main__':
 src=Path(sys.argv[1]) if len(sys.argv)>1 else D.parents[1]/'iros_20261212'/'review'/'domain_design.csv'
 rows=build(src)
 with (D/'base_crossover_proposal.csv').open('w',encoding='utf8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
  writer.writeheader();writer.writerows(rows)
 print(len(rows),'matched additions, 0 dispatched')
