"""Static GEO1 control replay, only to inspect candidate clear poses and jaw rate."""
import numpy as np
import json
from geo_rz import T, Q, phase, n, vn, dp, rt, read


def probe():
    best = read(Q/'report.json')['best']
    phase(best['dx'],best['dy'])
    for k,s in read(T/'geo1/plan.json')['scenes'].items():
        folder=T/'geo1'/k
        r=read(folder/'result.json')
        assert rt.sha(folder/'trace.npz')==r['trace'] and r['entry']
        with np.load(folder/'trace.npz',allow_pickle=False) as f:
            q,v,u=f['qpos'],f['qvel'],f['applied']
            estimate=f['control'][:,6:12]
        w=n.World(rt.OLD9,s)
        try:
            dp0=dp.DepthPose(s['side'])
            start=r['entry']['tick']
            a=w.writer.sensors
            out=[]
            for j in range(231):
                t=start+j
                p=a.proprio(q[t],v[t])
                jaw=.05+.05*u[t-1,8]
                point=vn.fk(s['side']).pose(p[16:22])[0]
                e=estimate[t]
                dist=np.linalg.norm(point-e[3:])
                visible=False
                if j%10==0:
                    m=dp0.estimate(p,*a.image(q[t],v[t])[1:])
                    visible=m is not None and np.linalg.norm(m[3:]-e[3:])<.04
                out.append((j,visible,dist,p[22],p[45],jaw))
            rates=[]
            for j in (155,195,205,215,220,225,230):
                z=out[j-10:j+1]
                rates.append([j,round(1000*min(float(y[3]) for y in z),2),
                              round(1000*max(abs(float(y[4])) for y in z),2)])
            print(json.dumps(dict(task=r['task'],visible_mm=[[j,round(float(dist*1000))]
                              for j,ok,dist,*_ in out if ok],window_jaw_min_rate_max=rates,
                              steps=0)),flush=True)
            assert w.tick==w.j.steps==0
        finally:
            w.close()


if __name__=='__main__':
    probe()
