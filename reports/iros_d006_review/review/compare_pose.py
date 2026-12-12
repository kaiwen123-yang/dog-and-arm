"""D006 paired record. The actor cannot access the reconstructed state. No run is issued."""
import numpy as np, json
from scipy.spatial.transform import Rotation
from n6_check import load,pair,G,read,sha

def video(k,filename):
    d=G/'jobs'/k
    r=read(d/'result.json')
    assert sha(d/'result.json')==read(G/'receipts'/(k+'.json'))['result_sha']
    assert r['sha256']==sha(d/'movie.mp4')and r['bytes']==(d/'movie.mp4').stat().st_size
    x=r['metadata']
    assert r['render_only'] and r['training_updates']==r['physics_steps']==0
    assert x['speed']==1 and x['fps']==25 and x['frames']==r['frames']
    for side,k2 in zip(('left','right'),x['pair'].split('|')):
        m,v,a=load(k2)
        assert m['root']==x['root'] and v['from_zero'] and not v['truncated']
        assert x[side]['full']==v['full']
    return {k:r[k]for k in ('key','frames','sha256','bytes')}|dict(name=filename,source=x['pair'],stream=r['stream'])

def delta(i):
    left=f'hyb{i}_no_leg:no_leg';right=f'old{i}_hybrid:hybrid'
    m,r,a=load(left);n,v,b=load(right)
    info=pair(left,right)
    def expanded(r):
        cfg=r['cfg'].copy()
        return {k:u for k,u in cfg.items()if k not in ('height','pitch','posture','delayed_yaw','depth_gain','target','max_depth')}
    assert expanded(r)==expanded(v) and r['cfg']['depth_gain']==0 and not r['cfg']['delayed_yaw']
    assert r['cfg']['posture']=='none'and v['cfg']['pitch']!=0 and v['cfg']['height']!=0
    assert r['detail']['axial_observer']==v['detail']['axial_observer']=='tx9'
    common=min(len(a['signals']),len(b['signals']))
    g,h=a['signals'][:common],b['signals'][:common]
    sel=np.flatnonzero(np.isin(g[:,0],[4,5])&np.isin(h[:,0],[4,5]))
    j=sel[::10]//10
    def q(x):return x['qpos'][j]
    def p(x):return x['sensor'][j]
    def tilt(x):return Rotation.from_quat(np.roll(q(x)[:,3:7],-1,axis=1)).as_euler('xyz',degrees=True)
    def diff(t):return np.max(abs(t(a)-t(b)),axis=0)
    def moment(k):
        def s(u):
            row=u[k-1]
            return dict(angle_deg=row[3],N=row[1],norm_mm=row[2]*1000,xyz_trz_mm=(row[8:11]*1000).tolist())
        return dict(elapsed_s=k/500,passive=s(g),active=s(h))
    times=[k for k in (11840,12140)if k<common]+[common]
    return dict(pair=info,last_common_ms=common*2,common_substeps=len(sel),snapshots=[moment(k)for k in times],
         max_delta_z_mm=diff(q)[2]*1.e3,delta_euler_deg=diff(tilt).tolist(),
         max_delta_legs_deg=np.rad2deg(float(diff(p)[:12].max())),max_delta_arm_deg=np.rad2deg(float(diff(p)[16:22].max())),
         max_delta_wheels_rad_s=float(diff(p)[35:39].max()),passive_causes=r['violations'],active_causes=v['violations'])

def old_panel():
    rows=[];cfg=None
    for i in range(3,9):
        k=f'gated{i:02}:delay20'
        m,r,a=load(k)
        old=f'D005:frozen{i:02}:forward'
        n,v,b=load(old)
        assert all(m[x]==n[x]for x in ('root','task','arm','scene','friction','damping','scale','params'))
        assert r['from_zero'] and v['from_zero'] and np.array_equal(a['qpos'][0],b['qpos'][0])
        assert np.array_equal(a['qvel'][0],b['qvel'][0])
        assert cfg is None or cfg==r['cfg']
        cfg=r['cfg']
        assert r['detail']['extra_ticks']==20 and cfg['delayed_yaw'] and r['detail']['turn_applied']==(r['detail']['light']<.5)
        rows.append(dict(label=k,before=old,root=m['root'],load=m['load'],before_ok=v['full'],after_ok=r['full'],
          early_before_ms=max(v['event_log'][1]['end_step']*2-v['entry']['tick']*20,0),early_after_ms=r['early_ms'],
          initial_N=r['detail']['adjust'][0][1],turn=r['detail']['turn_applied'],angle=r['max_angle'],peak_N=r['peak'],
          loaded_peak_N=r['loaded_peak'],gap_mm=r['max_tcp_mm'],before_sha=v['trace'],after_sha=r['trace']))
    return dict(cfg=cfg,rows=rows)
if __name__=='__main__':
    print(json.dumps(dict(videos=[video('film03','D006-03-hybrid.mp4'),video('leg03','D006-03-legs.mp4')],
        posture=[delta(k)for k in ('03','06')],unified=old_panel()),allow_nan=False))
