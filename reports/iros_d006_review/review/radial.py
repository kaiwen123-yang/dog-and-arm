"""Retrospective observer-only audit. No physical retries, no use of the judge for warnings.
The alert thresholds are exploratory, chosen after inspecting a failure. They are not a controller.
"""
from n6_check import G,load,read
from geo_rz import estimate_base
from effort_proxy import tcp_jacobian
from scipy.spatial.transform import Rotation
import numpy as np,json

def first3(v,h):
    p=np.flatnonzero((v[:-2]>=h)&(v[1:-1]>=h)&(v[2:]>=h))
    return int(p[0]+2) if len(p) else None

def case(label):
    m,r,a=load(label)
    assert m['task']=='pull25' and r['from_zero'] and not r['truncated']
    start=r['sw'];obs=a['sensor'];ctrl=a['control'];aux=a['aux']
    end=np.flatnonzero(ctrl[:,3]>=6)
    end=int(end[0])if len(end)else len(ctrl)
    indices=np.arange(start,end)
    def frame(i):
        p=obs[i,:52]
        R,pos=estimate_base(p,np.array([.6,.30]),np.pi/4,ctrl[i-1,8:15])
        guess=pos+R@tcp_jacobian(p[16:22])[0]
        x,y=guess[:2]-[1.5,-.425];radius=np.hypot(x,y)
        u=np.array([[y,-x,0.],[x,y,0.],[0,0,radius]])/radius
        return np.stack([u@R@aux[i,j:j+3]for j in (1,38)])
    projection=np.array([frame(i)for i in indices])
    delta=float(np.max(abs(projection[:,0,0]-aux[indices,4])))
    assert delta<2.e-5
    warnings={}
    for k,n in enumerate(('conv','tx9')):
        x=projection[:,k]
        for kind,values in [('radial',abs(x[:,1])),('tangent',abs(x[:,0])),('norm',np.linalg.norm(x,axis=1))]:
            warnings[n+'_'+kind]={str(h):first3(values,h)for h in (3.,4.,5.)}
    # Ground truth below this line scores the already-frozen diagnostic.
    s=a['signals']
    i=indices[-1];j=int(np.argmax(s[:,1]))
    def score(i):
        prev=s[(i-1)*10:i*10]
        angle=np.deg2rad(prev[:,3])+np.arctan2(.724,-.095)
        w=prev[:,14:17]
        true=np.c_[w[:,0]*np.sin(angle)-w[:,1]*np.cos(angle),
                   w[:,0]*np.cos(angle)+w[:,1]*np.sin(angle),w[:,2]]
        b=s[10*i:min(10*i+10,len(s))]
        theta=np.deg2rad(b[:,3])+np.arctan2(.724,-.095)
        x=b[:,14:17]
        now=np.c_[x[:,0]*np.sin(theta)-x[:,1]*np.cos(theta),
                  x[:,0]*np.cos(theta)+x[:,1]*np.sin(theta),x[:,2]]
        assert np.allclose(np.linalg.norm(now,axis=1),b[:,1])
        return dict(tick=int(i-start),control_sec=.02*int(i),prior_truth_N=true.mean(0).tolist(),
            prior_estimated_N=projection[i-start].tolist(),actual_next_N=now.tolist(),net_next_N=b[:,1].tolist(),
            actual_position_next_mm=(b[:,8:11]*1000).tolist(),unload_mm=float(aux[i,34]))
    last=score(i)
    return dict(key=label,root=r['root'],level=r['load'],success=r['full'],violations=r['violations'],
        start=start,end=end,duration_after_start_ms=2*(r['steps']-start*10),end_observation=last,turn=r['detail']['turn_applied'],
        peak_N=r['peak'],max_projected_abs_N=abs(projection).max(axis=0).tolist(),original_unit_check_N=delta,
        warnings=warnings,age_from_warning_ms={k:2*(r['steps']-10*(start+u['5.0'])) if not r['full'] and u['5.0'] is not None else None for k,u in warnings.items()})
if __name__=='__main__':
    names=['pitch%02d:pitch'%k for k in range(3,9)]+['panel%d_%s:policy'%(k,l)for k in (41,45)for l in ('lo','mid','hi')]
    names.extend(name+':policy' for name in sorted(read(G/'plans/22domain.json')['tasks']))
    rows=[case(n)for n in names]
    counts={}
    for k in rows[0]['warnings']:
        def count(h):
            hit=[r for r in rows if r['warnings'][k][h] is not None]
            return dict(trigger=len(hit),pass_trigger=sum(r['success']for r in hit),
                 overforce_trigger=sum('net_force' in r['violations']for r in hit),tcp_trigger=sum('TCP'in r['violations']for r in hit))
        counts[k]={h:count(h)for h in rows[0]['warnings'][k]}
    print(json.dumps(dict(n=len(rows),roots=len({r['root'] for r in rows}),success=sum(r['success']for r in rows),
        actual_force_failure=sum('net_force'in r['violations']for r in rows),counts=counts,rows=rows),allow_nan=False))
