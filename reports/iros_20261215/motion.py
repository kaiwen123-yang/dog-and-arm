"""Offline only. Forward kinematics of recorded qpos. No controller or integration."""
import numpy as np
import mujoco as mj
import hashlib, json,sys, csv
from pathlib import Path
from scipy.spatial.transform import Rotation
home=Path('/root/autodl-tmp')
new=home/'iros-causal-20261215'
model=home/'mm09-20261210'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
cache={}
def binding(side):
    if side not in cache:
        p=model/('B/native-models/'+side+'.mjb')
        assert sha(p)==read(model/'lock.json')['models'][side]
        m=mj.MjModel.from_binary_path(str(p))
        assert m.nq==32 and m.jnt_qposadr[m.joint('door_single_hinge').id]==31
        cache[side]=(m,mj.MjData(m),m.site('p4_grasp').id,m.site('door_single_'+('front' if side=='pull' else 'back')+'_handle').id,m.joint('door_single_hinge').id)
    return cache[side]
def decompose(q,side):
    m,d,site,handle,joint=binding(side)
    a=np.empty((len(q),9))
    for i,x in enumerate(q):
        d.qpos[:]=x
        mj.mj_kinematics(m,d)
        a[i,:3]=d.site_xpos[site]
        a[i,3:6]=d.site_xpos[handle]
        a[i,6:]=d.xanchor[joint]
    b=q[:,:3]
    rot=Rotation.from_quat(q[:,[4,5,6,3]])
    R=rot.as_matrix()
    p=a[:,:3]
    rel=rot.inv().apply(p-b)
    rad=a[:,3:6]-a[:,6:9]
    t=np.c_[-rad[:,1],rad[:,0],np.zeros(len(q))]
    t/=np.linalg.norm(t,axis=1)[:,None]
    t=t[:-1]+t[1:]
    t/=np.linalg.norm(t,axis=1)[:,None]
    db=np.diff(b,axis=0)
    turn=np.einsum('nij,nj->ni',np.diff(R,axis=0),.5*(rel[:-1]+rel[1:]))
    arm=np.einsum('nij,nj->ni',.5*(R[1:]+R[:-1]),np.diff(rel,axis=0))
    delta=np.diff(p,axis=0)
    assert np.max(np.abs(delta-db-turn-arm))<1e-10
    project=lambda v:np.r_[0.,np.cumsum((v*t).sum(1))*1000]
    base,tilt,hand,total=map(project,(db,turn,arm,delta))
    assert np.max(np.abs(base+tilt+hand-total))<1e-6
    gap=np.linalg.norm(p-a[:,3:6],axis=1)*1000
    deg=(rot*rot[0].inv()).as_euler('xyz',degrees=True)
    xy=1000*np.linalg.norm(b[:,:2]-b[0,:2],axis=1)
    def excursion(x):return np.max(abs(x-x[0]))
    legs=[i for i in range(7,23) if (i-7)%4!=3]
    mm=dict(time_s=(len(q)-1)/50,door_deg=np.rad2deg(q[-1,-1]-q[0,-1]),
        xy_peak_mm=xy.max(),z_peak_mm=1000*excursion(b[:,2]),
        roll_deg=excursion(deg[:,0]),pitch_deg=excursion(deg[:,1]),yaw_deg=excursion(deg[:,2]),
        rotation_peak_deg=np.rad2deg((rot*rot[0].inv()).magnitude().max()),
        arm_joint_peak_deg=np.rad2deg(excursion(q[:,23:29])),leg_joint_peak_deg=np.rad2deg(excursion(q[:,legs])),
        tcp_mm=total[-1],translate_mm=base[-1],rotate_mm=tilt[-1],body_mm=base[-1]+tilt[-1],arm_mm=hand[-1],
        body_peak_mm=np.max(np.abs(base+tilt)),body_abs_path_mm=np.abs(np.diff(base+tilt)).sum(),max_gap_mm=gap.max())
    return mm,np.c_[np.arange(len(q))/50,np.rad2deg(q[:,-1]),xy,base,tilt,hand,total,gap,deg]
def old():
    for n in ('005','006'):
        root=home/('iros-d'+n+'-20261212')
        for f in sorted((root/'jobs').glob('*/*/trace.npz')):
            r=read(f.parent/'result.json')
            if not r.get('from_zero') or r.get('truncated'):continue
            assert r['trace']==sha(f)
            with np.load(f,allow_pickle=False) as z:q=z['qpos']
            events={e['phase']:e['end_step'] for e in r['event_log']}
            assert 'grasp' in events and r['origin']==0 and len(q)==r['decisions']+1
            yield 'D'+n+'/'+str(f.parent.relative_to(root/'jobs')),r['task'],r['full'],r['failure'],r['root'],q,events['grasp'],events.get('open',r['steps']),r['steps']
def current():
    for f in sorted((new/'receipts').glob('*.json')):
        r=read(f)
        with np.load(new/'films'/(r['id']+'.npz'),allow_pickle=False) as z:x=z['sample']
        assert hashlib.sha256(x.tobytes()).hexdigest()==r['physical_sha']
        assert np.array_equal(x[:,0],np.arange(len(x))*10)
        end=next((round(t*500) for k,t in r['events'] if k=='open'),r['steps'])
        yield 'C/'+r['id'],r['task'],r['pass_strict'],r['failure'],r['initial'],x[:,1:33].astype(float),r['opening'],end,r['steps']
def main():
    from itertools import chain
    out=[];plots={}
    for run,task,passed,failure,root,q,start,end,steps in chain(current(),old()):
        lo=(start+9)//10
        hi=min((min(end,steps-1))//10,len(q)-1)
        row=dict(run=run,task=task,passed=int(passed),failure=failure or '',root=root,start=start,end=end,samples=max(0,hi-lo+1))
        if hi>lo:
            side='pull' if task.startswith('pull') else 'push'
            mm,x=decompose(q[lo:hi+1],side)
            row.update({k:round(float(v),6) for k,v in mm.items()})
            if run.startswith('C/replay') or run in ('D006/panel41_hi/policy','D006/panel45_hi/policy','D005/phase16_hi/refined'):
                plots[run]=x[sorted(set(range(0,len(x),max(1,len(x)//200)))|{len(x)-1})].round(5).tolist()
                print(run, row,flush=True)
        out.append(row)
    assert len(out)==772
    with open('motion.csv','w',encoding='utf8',newline='') as g:
        w=csv.DictWriter(g,list(max(out,key=len)));w.writeheader();w.writerows(out)
    Path('paths.json').write_text(json.dumps(dict(columns='s deg xy_mm translate_mm rotate_mm arm_mm tcp_mm gap_mm roll pitch yaw'.split(),cases=plots),separators=(',',':')))
if __name__=='__main__':main()
