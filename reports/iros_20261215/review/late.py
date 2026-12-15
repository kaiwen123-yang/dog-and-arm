"""Read high and pull90 recorded arrays on D54, no controller calls."""
import hashlib, json
from pathlib import Path as P
import numpy as np
from scipy.spatial.transform import Rotation
curves={}
for study,groups in [
    ('pull90',('final','armcontrol')),
    ('high',('armhigh','frozenhigh','revise40','coordinated','simultaneous'))]:
    root=P('/root/autodl-tmp/iros-'+study+'-20261215')
    for f in sorted((root/'receipts').glob('*.json')):
        r=json.loads(f.read_bytes())
        if r['group'] not in groups:continue
        key=r['id']
        with np.load(root/'films'/(key+'.npz'),allow_pickle=False) as arr:y=arr['sample']
        assert hashlib.sha256(y.tobytes()).hexdigest()==r['physical_sha']
        x=y[y[:,65]>0].astype(float)
        a=np.rad2deg(x[:,32])
        e=Rotation.from_quat(x[0,[5,6,7,4]]).apply([1.,0.,0.])[:2]
        mm=1000*(x[:,1:3]-x[0,1:3])@(e/np.linalg.norm(e))
        ref=x[:,66]*1000
        g={}
        for deg in [35,40,48,53,55,56,58,59,59.55]:
            inds=np.flatnonzero(a>=deg)
            if len(inds)==0:continue
            i=int(inds[0])
            g[str(deg)]=dict(t=round((x[i,0]-r['opening'])*.002,3),actual=round(float(mm[i]),5),
                  request=round(float(ref[i]),5),left_to_end=round(float(ref[-1]-ref[i]),5),
                  actual_to_end=round(float(mm[-1]-mm[i]),5),span=round(float(np.ptp(mm[i:])),5))
        curves[key]=dict(pass_full=r['pass_strict'],end_angle=r['door_deg'],points=g)
def report(group):
    rows=[v['points'] for k,v in curves.items() if k.startswith(group+'-') and '58' in v['points']]
    change=lambda x,y:[abs(r[str(x)]['request']-r[str(y)]['request']) for r in rows]
    vals={'request35to40':change(35,40),'request48to58':change(48,58),
          'request58toend':[abs(r['58']['left_to_end']) for r in rows],
          'net58toend':[abs(r['58']['actual_to_end']) for r in rows],
          'span58toend':[r['58']['span'] for r in rows]}
    return {'n':len(rows),**{k:list(map(float,[min(v),np.median(v),max(v)])) for k,v in vals.items()}}
summary={k:report(k) for k in ['final','armcontrol','armhigh','frozenhigh','revise40','coordinated','simultaneous']}
assert len(curves)==84
print(json.dumps(dict(summary=summary,curves=curves),indent=1))
