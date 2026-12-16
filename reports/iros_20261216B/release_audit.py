"""Read only. D54 run root, python -B - <.../release_audit.py > .../release_audit.json"""
from pathlib import Path as P
import hashlib,json,itertools,statistics as st
def read(p):return json.loads(P(p).read_bytes())
d=read('delivery/handover.checked.json')
assert d['n']==104 and d['policies']==['original','dwell','residual']
q=[v for v in d['cases']if v['id']!=920]
assert len(q)==32 and len({(v['id'],v['profile'])for v in q})==32
res={}
for i in range(2):
    delta=[sum(int(v['passed'][2])-int(v['passed'][i])for v in q if v['id']==k) for k in range(1101,1109)]
    extreme=sum(abs(sum(a*b for a,b in zip(delta,v)))>=abs(sum(delta))for v in itertools.product([-1,1],repeat=8))
    res[d['policies'][i]]=dict(delta=delta,extreme=extreme,n=256,
        wins=[[r['id'],r['profile']]for r in q if r['passed'][2] and not r['passed'][i]],
        losses=[[r['id'],r['profile']]for r in q if not r['passed'][2] and r['passed'][i]])
stats=[]
for item in q:
    g=[]
    for i,m in enumerate(d['policies']):
        root=P('extra/handover')
        name='letgo'+m+'-push15-'+str(item['id'])+'-both-'+item['profile']+'-p6'
        r=read(root/'receipts'/(name+'.json'))
        assert r['id']==name and r['pass_strict']==item['passed'][i]
        h=r['handoff'];idx=h['release']-r['opening'];e=r['case']['env']
        assert h['release']-h['start']==round(item['hold_s'][i]*500)
        t=h['start']-r['opening']+h['force_trace'][-1][0]
        off=e['onset']+e['ramp']+e['duration'];assert r['off_tick']==off
        g.append(dict(hold_s=item['hold_s'][i],release_s=idx*.002,failed=r['failure'],
             prior_projection=h['force_trace'][-1][1],prior_at_s=t*.002,
             last_angle=r['door_deg'],record_end_s=(r['steps']-r['opening'])*.002,
             relative_to_cut_s=(idx-off)*.002,plateau_active=item['profile']in ('sustain','reverse') and off<=idx<=off+1499,
             magnitude_Nm=e['torque_Nm'],sensor_delay=e['delay']))
    stats.append(dict(case=item['id'],profile=item['profile'],policies=g))
print(json.dumps(dict(order=d['policies'],hold_mean=[st.mean(r['hold_s'][j]for r in q) for j in range(3)],
    onset_comparison=res,stats=stats),indent=1,allow_nan=False))
