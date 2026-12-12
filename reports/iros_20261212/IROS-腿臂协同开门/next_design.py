"""Planning artifact only. No launch, device, credential or network calls."""
from pathlib import Path
import csv,itertools,json,hashlib
root=Path(__file__).parent
tasks=('pull15','pull25','push15','push25')
design=[]
def put(block,task,scene,arm,**more):
 r={'block':block,'task':task,'scene_family':scene,'arm':arm,'status':'proposal_only','hardware':False,**more}
 r['cell']=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()[:16]
 design.append(r)
for t,j,level,site,ctrl in itertools.product(tasks,range(8),['low','mid','high'],['original','best_clearance','robust_arc','opposite','adjacent'],['FX','RZ']):
 put('1-load-opportunity',t,f'F1-{t}-{j:02}',ctrl,load=level,site=site,condition='feasible set fixed without outcome lookahead')
for t,j,sensor in itertools.product(tasks,range(32),['wrist','wrist_bodycam','wrist_lidar','wrist_bodycam_lidar']):
 put('2-sensor',t,f'F2-{t}-{j:02}',sensor,condition='same odometry, correction and time budget')
for fail,t,j,arm in itertools.product(['premature','occluded_free','uncertain_load','retreat_blocked'],tasks,range(4),['legacy','hold','retract_recheck','replan']):
 put('3-local-recovery',t,f'F3-{fail}-{t}-{j:02}',arm,condition=fail)
for block,tag in [('3-from0','F4'),('4-matrix','F5')]:
 for t,j,k in itertools.product(tasks,range(32),range(4)):
  arms=['legacy','hold','retract_recheck','replan'] if block=='3-from0' else ['baseline_fixed','baseline_gated','risk_fixed','risk_gated']
  put(block,t,f'{tag}-{t}-{j:02}',arms[k],condition='whole episode, no reset')
assert len(design)==960+512+256+512+512==len({a['cell']for a in design})
with (root/'下一批开发条件.csv').open('w',encoding='utf-8-sig',newline='') as fp:
 w=csv.DictWriter(fp,fieldnames=['cell','block','task','scene_family','arm','load','site','condition','status','hardware'])
 w.writeheader();w.writerows(design)
print(len(design),len(set(r['scene_family']for r in design)))
