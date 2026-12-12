"""P6-v2 positional intervention on engineering scenes. Fixed start, scoring and parking, CPU native. Teacher auxiliary study only."""
from contact_probe import *
def measure(i,variant):
    t0=time.monotonic()
    base=f'teacher_engineering__raw_s0_{i:04}';pr=rt.row(base)
    assert pr['split']=='engineering' and pr['mode']=='clean' and pr['code']==rt.source()
    with np.load(rt.locked(base,'motion.npz'),allow_pickle=False)as ref:
        f0=ref['force'];q0=ref['qpos'];u0=ref['commands']
    draw=n.draws('engineering')[i]
    w=n.World(rt.OLD9,draw); n.enable(w,.003);n.clock_only(w)
    assert w.m.opt.timestep==.002 and w.m.nu==23 and pr['draw']==draw['id']
    initial=w.d.qpos.copy();assert np.array_equal(initial,q0[0])
    factor=1.
    shift=factor*np.array([.010,0.] if draw['side']=='pull' else [-.005,-.010])
    sh=w.teacher
    fixed=w.j.station.copy(); park=w.j.parking.copy()
    move_tick=0 if variant=='DI' else None
    if move_tick==0:sh.ref_xy=fixed+shift
    assert np.array_equal(w.j.station,fixed) and np.array_equal(sh.parking,park)
    paid=Counter();meter=w.j.observe;logs=[];different=None;switch_tick=None
    def hook(*args,**kwargs):
        phase=w.j.i
        c=meter(*args,**kwargs);a=w.j.last
        q=args[1]
        mg=np.minimum(q[w.j.arm_q]-w.j.ranges[:,0],w.j.ranges[:,1]-q[w.j.arm_q])
        logs.append([phase,a['tcp_handle_m'],a['jaw_m'],a['net_door_n'],*c.finger_normal,a['station_error_m'],a['heading_error_deg'],*q[:2],a['hinge_deg'],np.min(mg),a['base_speed_m_s'],int(a['both'])])
        return c
    w.j.observe=hook
    enabled=[False]
    try:
        o=w.observe()
        with arm_interp(w,enabled):
            while not o['done']:
                assert paid['paid']<9702
                # No live judging data used to turn interpolation on or off. Only the teacher's internal command phase.
                enabled[0]=variant.endswith('I') and o['teacher_phase']=='open'
                if enabled[0] and switch_tick is None:switch_tick=w.tick
                if move_tick is None and o['teacher_phase']=='settle' and sh.good_time>=.30:
                    sh.ref_xy=fixed+shift;move_tick=w.tick
                cmd=np.clip(o['expert'].copy(),-n.SCALE,n.SCALE)
                if different is None and (w.tick>=len(u0) or not np.array_equal(cmd.astype('f'),u0[w.tick].astype('f'))):different=w.tick
                o=n.record_step(w,o,cmd,'teacher',paid)
        assert np.array_equal(w.j.station,fixed) and np.array_equal(w.j.parking,park)
        f=np.array(logs);F=f[:,:8].astype('f'); q=np.asarray(w.writer.arrays['qpos'])
        def fd(x,y):
            u=min(len(x),len(y));z=np.flatnonzero((x[:u]!=y[:u]).any(-1))
            return int(z[0]) if len(z) else (None if len(x)==len(y) else u)
        forcemismatch=fd(F,f0)
        def features(x):
            if len(x)==0:return None
            return dict(n=len(x),peak_N=float(x[:,3].max()),impulse_Ns=float(x[:,3].sum()*.002),over_ms=int(2*(x[:,3]>6.).sum()),tcp_max_mm=1000*float(x[:,1].max()),xy_max_mm=1000*float(x[:,6].max()),joint_margin_deg=float(np.rad2deg(x[:,11].min())),both_ms=int(x[:,13].sum())*2)
        wload=f[(f[:,0]==4)|(f[:,0]==5)]
        events=w.j.events
        out=dict(move_tick=move_tick,i=i,variant=variant,scene=draw['id'],task=pr['task'],events=w.j.i,full=bool(w.j.passed),failure=(w.j.failure or {}).get('reason'),teacher_failure=w.teacher.failure,steps=paid['steps'],decisions=paid['paid'],dt=.002,base_wave_sha=hashlib.sha256(f0.tobytes()).hexdigest(),wave_sha=hashlib.sha256(F.tobytes()).hexdigest(),different_q_tick=fd(q,q0),different_f_step=forcemismatch,different_cmd_tick=different,old_events=pr['events'],old_steps=pr['steps'],switch_tick=switch_tick,peak=float(f[:,3].max()),end_force=float(f[-1,3]),end_tcp_mm=f[-1,1]*1000,max_angle=float(f[:,10].max()),at_e2_mm=((f[events[1]['end_step']-1,8:10]-fixed)*1000).tolist() if len(events)>=2 else None,at_e4_mm=((f[events[3]['end_step']-1,8:10]-fixed)*1000).tolist() if len(events)>=4 else None,assigned_mm=(shift*1000).tolist(),fixed_station=fixed.tolist(),fixed_park=park.tolist(),travel_end_mm=float(w.j.last['parking_error_m']*1.e3),opening=features(wload),before_opening=features(f[f[:,0]<4]),over6_ms=int(2*(f[:,3]>6.).sum()),events_log=events,first_failure=w.j.failure,parent=pr['files']['motion.npz'],elapsed=round(time.monotonic()-t0,3),rv=rev,phase_peak=[float(f[f[:,0]==k,3].max()) if np.any(f[:,0]==k) else None for k in range(12)])
        print(json.dumps(out,ensure_ascii=True,allow_nan=False,default=lambda x:x.item()),flush=True)
    finally:w.close()
if __name__=='__main__':
    for pair in sys.argv[1:]:
        index,variant=pair.split(':');measure(int(index),variant)


