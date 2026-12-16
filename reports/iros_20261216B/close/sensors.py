"""Replay only through the twentieth OPEN sample, compare measured forces to delayed proxies.
No suffix is replayed here. Reuse archived samples when their full logged prefix matches.
"""
from opening import *
import opening as o
import follow,guard92
from collections import deque
from concurrent.futures import ProcessPoolExecutor

class Sampled(BaseException):pass
def replay(k):
    dst=P('signals')/(k+'.json')
    if dst.is_file():return k
    r=read(OUT/(k+'_open.json'))
    case=r['entry']['c']
    front=k.startswith('pull')
    x=np.load(OUT/r['array'])['film']
    if front:cls=Fork
    else:
        code=inspect.getsource(Fork).replace('class Fork(MidArc):','class Back(guard92.Balance):')
        scope=globals()
        exec(compile(code,'<back>','exec'),scope)
        cls=scope['Back']
    high92.precheck=verify
    high92.boot(cls)
    old=p6.settings
    def settings(stage,j):
        cfg=old('mobile' if front else 'push',j)
        cfg['target_angle_deg']=r['entry']['goal']
        return cfg
    driver=cls(case)
    capture=follow.Tracking.observe
    samples=[]
    history=deque(maxlen=10)
    def observe(self,m,d,t,q,v,target,phase,contacts):
        if phase=='open' and (self.k-1)%10==0:
            a=self.ctrl.log[-1]
            assert len(history)==10 and a[0]==self.k-1
            fd,fh=np.mean(history,axis=0)
            assert np.allclose(fh,a[-3:],atol=1e-10)
            samples.append([int(a[0]),*contacts.door_force,*contacts.hand_force,*fd,*fh,*a[37:43]])
        history.append(np.r_[contacts.door_force,contacts.hand_force].reshape(2,3))
        capture(self,m,d,t,q,v,target,phase,contacts)
        if len(samples)==20:raise Sampled
    with patch.object(pilot,'Driver',lambda _:driver),patch.object(pilot,'torque',engine.external),patch.object(p6,'settings',settings),patch.object(follow.Tracking,'observe',observe):
        try:pilot.evaluate(SRC/'shadow',case)
        except Sampled:pass
        else:raise AssertionError(k)
    y=np.asarray(driver.track,dtype='<f4')
    assert np.array_equal(y,x[:len(y)]) and driver.prefix==r['grasp_prefix'] and driver.start==r['opening'],k
    put(dst,dict(name=k,opening=driver.start,samples=samples,rows=len(samples),
                 matching_film_prefix=len(y),prefix=r['grasp_prefix']))
    print('replayed',k,len(y),flush=True)
    return k

def summarize():
    report=[]
    for k in sorted(P('signals').glob('*.json')):
        v=read(k);name=k.stem
        original=read(OUT/(name+'_open.json'))
        if not original['ready']:continue
        with np.load(OUT/original['array'],allow_pickle=False) as z:
            a=z['film'];film=a[a[:,65]>0][6:20]
        data=np.asarray(v['samples'])[6:20]
        assert len(data)==14 and np.array_equal(data[:,0],film[:,0])
        assert np.allclose(data[:,1:4],film[:,62:65],rtol=1e-6,atol=1e-7)
        assert np.max(abs(data[:,1:4]-data[:,4:7]))<1e-10 and np.max(abs(data[:,7:10]-data[:,10:13]))<1e-10
        goal=original['entry']['goal']
        rx=.095 if name.startswith('push') else -.095
        angle=film[:,32]
        radius=np.c_[rx*np.cos(angle)-.724*np.sin(angle),rx*np.sin(angle)+.724*np.cos(angle)]
        tangent=np.c_[-radius[:,1],radius[:,0]]/np.linalg.norm(radius,axis=1)[:,None]
        projected=-np.mean((data[:,1:3]*tangent).sum(1))
        fx=float(np.mean(film[:,62].astype(float)))
        if original['entry']['source']:
            source=original['entry']['source']
            with np.load(SRC/'snapshots'/(source+'.npz'),allow_pickle=False) as z:old=z['x'][6:20]
            assert np.array_equal(old[:,0],data[:,0]) and np.allclose(old[:,40],data[:,16],atol=1e-6)
        avg=data.mean(0)
        first=read(OUT/(name+'_gate_return.json')) if (OUT/(name+'_gate_return.json')).is_file() else None
        if first:assert abs(fx-first['mean_fx_N'])<1e-10
        report.append(dict(case=name,goal=goal,side='back' if rx>0 else 'front',slot=original['entry']['c']['env']['slot'],
            dt=20,n=14,first_tick=int(data[0,0]),last_tick=int(data[-1,0]),open_step=original['opening'],
            sampled_door_X=fx,sampled_hand_X=avg[4],window_door_X=avg[7],window_hand_X=avg[10],
            PD_X=avg[13],dynamic_X=avg[16],resistive_tangent_N=projected,
            force_on=fx>=.95,dyn_on=avg[16]>=.95,PD_on=avg[13]>=.95,
            X_rmse=float(np.sqrt(np.mean((data[:,16]-data[:,10])**2))),
            archived_dyn_checked=bool(original['entry']['source']),suffix_available=bool(first)))
    return report
if __name__=='__main__':
    P('signals').mkdir(exist_ok=True)
    if '--replay' in sys.argv:
        n=int(sys.argv[-1])
        assert 1<=n<=3
        with ProcessPoolExecutor(max_workers=n,max_tasks_per_child=1) as pool:list(pool.map(replay,inputs()))
    rows=summarize()
    put(P('signals.json'),dict(summaries=rows,raw=[read(k)for k in sorted(P('signals').glob('*.json'))],
        columns='tick doorXYZ handXYZ previous_20ms_doorXYZ previous_20ms_handXYZ delayed_PD_XYZ delayed_dynamics_XYZ'))
    print('agreement',sum(x['dyn_on']==x['force_on'] for x in rows),len(rows))
