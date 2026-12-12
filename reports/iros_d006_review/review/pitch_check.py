"""Six old starts and stage-specific interventions. D006 independent review."""
from n6_check import load,read,sha,G,F
import json
import numpy as np
from scipy.spatial.transform import Rotation
from tx_model import Sense
from effort_proxy import tcp_jacobian
def smooth(x):
    x=np.clip(x,0.,1.);return x**3*(10-15*x+6*x*x)
def keyvals(row):
    return {k:row[k]for k in ('trace','id','root','task','load','full','early','events','violations','peak','loaded_peak','max_angle','max_tcp_mm','steps','sw','ikfail','leg_margin','arm_margin','low_clip_ticks','loaded_slip','station_peak_mm','heading_peak_deg')}
def check(i,base):
    item=f'pitch{i:02}:pitch'
    m,r,a=load(item)
    n,v,b=load(f'D005:frozen{i:02}:forward')
    assert r['cfg']==base and r['from_zero'] and v['from_zero'] and not r['truncated']
    for name in ('root','task','load','arm','friction','damping','scene','phase','params','scale'):assert m[name]==n[name]
    assert np.array_equal(b['qpos'][0],a['qpos'][0]) and np.array_equal(b['qvel'][0],a['qvel'][0])
    s,aux,c,g,q=(a[k]for k in ('sensor','aux','control','signals','qpos'))
    mask=np.isin(g[:,0],[4,5]);z=g[mask]
    assert np.isclose(z[:,1].max(),r['loaded_peak']) and np.isclose(z[:,2].max()*1000,r['max_tcp_mm'])
    if r['full']:
        assert z[:,1].max()<=6 and z[:,2].max()<=.005 and z[:,4].max()<=.020 and z[:,5].max()<=2
        assert z[:,17].all() and z[:,6].all()
    k=r['sw'];start=k-119
    end=int(np.flatnonzero(c[:,3]>=6)[0])if (c[:,3]>=6).any()else len(c)
    assert aux[start,0]==-119
    ex=float(c[start-1,8]);u=float(smooth((ex-.00045)/.0021))
    assert abs(r['detail']['pre_x']-ex)<1e-9 and abs(u-r['detail']['trim'])<1e-7
    phase=aux[start:k,0]
    w=u*smooth((phase+118)/18)*smooth((-30-phase)/18)
    expected=w[:,None]*[.008,-.0016,.0023]
    np.testing.assert_allclose(aux[start:k,-3:],expected,atol=1e-10,rtol=1e-8)
    np.testing.assert_allclose(a['low'][start:k,:2],expected[:,1:],atol=1e-10)
    assert np.max(abs(a['applied'][start:k,0]-expected[:,0]))<1.e-7
    enable=np.r_[False,np.maximum.accumulate(c[:end-1,3]>=4)]
    def estimator(name):return Sense(name,'mean').batch(s[:end,:52],s[:end,52:75],enable)[k:end]
    fb=estimator('body5')
    ft=estimator('tx9')
    projection=tcp_jacobian(s[k:end-1,16:22])[2][:,:,-1]
    f=np.sum(ft[1:]*projection,axis=1)
    D=np.r_[0.,np.cumsum(.02*(.18781047*f+.07461221*f*abs(f)))]
    err=[float(np.max(abs(fb-aux[k:end,1:4]))),float(np.max(abs(ft-aux[k:end,38:41]))),float(np.max(abs(D-aux[k:end,28])))]
    assert max(err)<5.e-5
    median=float(np.median(aux[k+7:k+12,4]));light=1.-float(smooth((median-.50)/.65))
    assert abs(light-r['detail']['light'])<1.e-6 and (light<.5)==r['detail']['turn_applied']
    delay=r['entry']['tick']*20-2*r['event_log'][1]['end_step']
    assert delay>=0 and r['clean_full']==r['full']
    ev=np.asarray([e['end_step'] for e in r['event_log']])
    out=dict(key=item,source=keyvals(v),candidate=keyvals(r),job_sha=sha(G/'jobs'/f'pitch{i:02}'/'result.json'),
        x_mm=ex*1000,gate=u,light=light,turn=light<.5,start_N=median,actual_peak_D_mm=float(D.max()),
        observer_errors=err,pregrasp_shift_mm=float(1000*np.linalg.norm(q[k,:2]-q[start,:2])),
        delta_pitch_degree=float((Rotation.from_quat(np.roll(q[[start,k],3:7],-1,axis=1)).as_euler('xyz',degrees=True)[1,1]-
                                  Rotation.from_quat(np.roll(q[[start,k],3:7],-1,axis=1)).as_euler('xyz',degrees=True)[0,1])),
        delay_ms=delay,events_s=(ev*.002).tolist(),motion_at_entry=(q[k,:3]*1000).tolist(),removals={})
    if i not in (3,6):return out
    for path in sorted((G/'jobs').glob(f'cause{i:02}_*/result.json')):
        d=path.parent.name;tag=d.split('_',1)[1]
        nm,y,yy=load(d+':'+tag)
        assert all(m[k0]==nm[k0] for k0 in ('root','task','load','arm','scene','friction','damping','scale','params'))
        assert y['from_zero'] and not y['truncated'] and y['cfg']['pre_end']==r['cfg']['pre_end']==-30
        diff={p:y['cfg'].get(p)for p in (set(y['cfg'])|set(base)) if y['cfg'].get(p)!=base.get(p)}
        def targets(a):return np.c_[a['low'][:,30:46].clip(-1.,1.),a['control'][:,-7:]]
        N=min(len(yy['control']),len(c))
        j=np.flatnonzero((targets(a)[:N]!=targets(yy)[:N]).any(1));b0=int(j[0]) if j.size else N
        assert np.array_equal(a['qpos'][:b0+1],yy['qpos'][:b0+1])
        common=min(10*b0,y['steps'],r['steps'])
        assert np.array_equal(g[:common],yy['signals'][:common])
        out['removals'][tag]=dict(changed=diff,common_steps=common,same_until_termination=bool(not j.size),row=keyvals(y))
    return out
if __name__=='__main__':
    cfg=read(G/'jobs/pitch06/pitch/result.json')['cfg']
    rows=[check(i,cfg)for i in range(3,9)]
    assert len(rows[0]['removals'])==10 and len(rows[3]['removals'])==14
    print(json.dumps(dict(version='pitch',physical_roots=len(set(r['source']['root']for r in rows)),
       baseline=sum(r['source']['full']for r in rows),success=sum(r['candidate']['full']for r in rows),
       clean=sum(r['candidate']['full'] and r['delay_ms']>=0 for r in rows),cfg=cfg,rows=rows),allow_nan=False))
