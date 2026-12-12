"""Conditional engineering-set native branch at the first archived visual revocation. No oracle or judge input to active decision.
Keep request targets equal to the last applied arm command and request base standstill for 25 or 100 commands.
This tests suppression of immediate failures only, not re-observation or full control."""
from contact_probe import *
def run_one(i,variant):
    start=time.monotonic()
    name=f'closed-vis-geometric-1901-40960-{i:02}';old=rt.row(name)
    j=rt.read(rt.path(name)/'job.json')
    assert j['split']=='engineering' and not j.get('oracle') and j['i']==i and j['group']=='servo' and j['code']==rt.source()
    with np.load(rt.locked(name,'motion.npz'),allow_pickle=False) as f:
        x=f['trace'];q0=f['qpos'];v0=f['qvel'];f0=f['wave']
    cuts=np.flatnonzero(np.diff(x[:,2])<0)+1
    if not len(cuts):
        print(json.dumps(dict(i=i,variant=variant,job=name,eligible=False,events=old['events'],steps=0,decisions=0,parent=old['files']['motion.npz'])))
        return
    k=int(cuts[0]);assert len(x)==old['paid'] and len(f0)==old['steps'] and int(x[k,0])==k
    d=plant.scene(j);w=n.World(rt.OLD9,d);n.enable(w,.003);n.clock_only(w)
    meter=w.j.observe;f=[]
    def measure(*a,**kw):
        res=meter(*a,**kw);z=w.j.last;f.append([z['net_door_n'],z['tcp_handle_m'],z['station_error_m'],z['hinge_deg']]);return res
    w.j.observe=measure
    paid=Counter();orig=np.clip(x[:,20:29],-n.SCALE,n.SCALE)
    try:
        o=w.observe()
        while w.tick<k and not o['done']:
            o=n.record_step(w,o,orig[w.tick],'student',paid)
        def firstdiff(a,b):
            t=min(len(a),len(b));ix=np.flatnonzero((a[:t]!=b[:t]).any(axis=1))
            return int(ix[0]) if len(ix) else None
        prefix=np.array(f)
        dq=firstdiff(np.array(w.writer.arrays['qpos']),q0[:k+1])
        dv=firstdiff(np.array(w.writer.arrays['qvel']),v0[:k+1])
        df=firstdiff(prefix,f0[:10*k])
        match=w.tick==k and not o['done'] and len(prefix)==10*k and all(v is None for v in [dq,dv,df])
        spec=dict(i=i,variant=variant,scene=old['draw'],task=old['task'],parent=old['files']['motion.npz'],eligible=True,
             trigger_tick=k,match=match,dq=dq,dv=dv,df=df,phase=int(x[k,1]),steps=paid['steps'],decisions=paid['paid'],
             ref_step_delta=len(f0)-10*k,ref_failure=old['failure'],ref_peak500=float(f0[k*10:k*10+250,0].max()),
             jump=float(abs(orig[k,2:8]-orig[k-1,2:8]).max()),ref_xy_mm=1000*float(f0[10*k-1,2]))
        if not match:
            print(json.dumps(spec));return
        prior=orig[k-1].copy()
        may_rewind=float(o['p'][22])>.070 and k>71 and np.max(abs(np.diff(orig[k-71:k,2:8],axis=0)))<.05
        spec.update(rewind_allowed=bool(may_rewind),jaw_mm=1000*float(o['p'][22]),tcp_before_mm=1000*float(f0[10*k-1,1]))
        assert np.array_equal(prior.astype('f'),w.writer.arrays['high9_applied'][-1])
        # Z = brake base only, H = hold arm and jaw only, P = both. Z/H use the recorded other channel: attribution only.
        lim=k+100 if variant in ('P','R') else min(k+25,len(orig))
        while not o['done'] and w.tick<lim:
            ctrl=prior.copy() if variant in ('P','R') else orig[w.tick].copy()
            if variant in ('P','Z','R'):ctrl[:2]=0.
            if variant in ('P','H'):ctrl[2:]=prior[2:]
            if variant=='R' and may_rewind:
                jback=min(70,max(0,w.tick-k-9))
                ctrl[2:8]=orig[max(0,k-1-jback),2:8]
            o=n.record_step(w,o,ctrl,'student',paid)
        b=np.array(f)[10*k:]
        same=min(len(f0)-10*k,250)
        spec.update(steps=paid['steps'],decisions=paid['paid'],poststeps=len(b),
            reason=(w.j.failure or {}).get('reason'),events=w.j.i,
            failure_within500=bool(w.j.failure and len(b)<=250),
            failure_within_matched_window=bool(w.j.failure and len(b)<=same),
            tcp_end_mm=1000*float(b[-1,1]),end_speed_mm_s=1000*float(w.j.last['base_speed_m_s']),end_yaw_deg=float(w.j.last['heading_error_deg']),end_jaw_mm=1000*float(w.j.last['jaw_m']),peak500=float(b[:250,0].max()),peak=float(b[:,0].max()),xy_end_mm=float(1e3*b[-1,2]),
            xy_max500_mm=float(1e3*b[:250,2].max()),min_tcp_mm=float(1e3*b[:,1].min()),
            wave_sha=hashlib.sha256(b.tobytes()).hexdigest(),elapsed=time.monotonic()-start)
        print(json.dumps(spec,allow_nan=False,default=lambda x:x.item()),flush=True)
    finally:w.close()
if __name__=='__main__':
    for key in sys.argv[1:]:
        i,t=key.split(':');run_one(int(i),t)

