"""Causal threshold on already measured OPEN forces. These are simulated contacts.
Threshold carried from the old 0.95 N OPEN gate but using the measured, not estimated,
force channel. Bounded closing speed and the same contact/exit tests for both arms.
"""
from distal import *
import distal
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl

def choose(samples):
    # No scene ID or friction parameters. This window ends at the 20th 50 Hz opening sample.
    assert samples.ndim==2 and samples.shape[1]==3 and len(samples)==14
    signal=float(np.mean(samples[:,0].astype(float)))
    on=signal>=.95
    return dict(speed=1.8,lead=.4,yaw=-23 if on else 0,pinch=3 if on else 0,
                trim=0.,brake=.65,side=3.6 if on else 0.,back=.8 if on else 0.),signal
def simulate(prefix,mode,opt):
    def rebuild(p):
        restored=distal.fresh(p,opt)
        restored[4]['retreat_distance_m']=.100
        return restored
    source=inspect.getsource(c.simulate)
    v="speed=opt['speed']*min(1.,elapsed/1.5)"
    assert source.count(v)==1
    source=source.replace(v,v+"*(1-opt['brake']*ramp((2.5-theta)/2.3))")
    scope=dict(c.__dict__,restore=rebuild)
    exec(compile(source,'<gated-close>','exec'),scope)
    return scope['simulate'](prefix,mode,opt)
def one(item):
    name,mode,hashes=item
    path=OUT/(name+'_gate_'+mode+'.json')
    prefix=read(OUT/(name+'_open.json'))
    if path.exists():
        r=read(path)
        assert r['hashes']==hashes and sha((OUT/r['array']).read_bytes())==r['array_sha']
        return r
    assert verify()==prefix['source_build']
    with np.load(OUT/prefix['array'],allow_pickle=False) as z:
        samples=z['film']
        segment=samples[samples[:,65]==1][6:20]
    assert segment[-1,0]<prefix['steps']
    opt,s=choose(segment[:,62:65])
    t=time.monotonic()
    r,x,y=simulate(prefix,mode,opt)
    npz=path.with_suffix('.npz')
    # A repeated execution remains an independent receipt but reuses byte-identical arrays.
    alias=None
    for old in OUT.glob(name+'_*.json'):
        a=read(old)
        if a.get('suffix_sha')==r['suffix_sha']:
            f=OUT/a['array']
            with np.load(f,allow_pickle=False) as z:
                if not (np.array_equal(z['dense'],x) and np.array_equal(z['film'],y)):continue
            alias=old.name;npz=f;h=a['array_sha']
            assert sha(f.read_bytes())==h
            break
    if not alias:h=store(npz,dense=x,film=y)
    r.update(variant='gate_'+mode,case=name,array=npz.name,array_sha=h,at=now(),
             hashes=hashes,wall_s=time.monotonic()-t,mean_fx_N=s,first_tick=segment[0,0],
             last_tick=segment[-1,0],reuses=alias,threshold_N=.95,retreat_m=.1)
    put(path,r)
    print(now(),name,mode,round(s,4),r['full'],r['strict'],r['reason'],round(r['end_deg'],3),
          round(r['peak_N'],3),len(r['missing_steps']),alias,flush=True)
    return r
def run(tag,names,workers=3):
    hs={k:sha(P('src',k).read_bytes()) for k in ('gate.py','distal.py','tail.py','probe.py','opening.py','closing.py')}
    items=[(k,mode,hs) for mode in ('return','station') for k in names]
    f=P(tag+'.plan.json')
    if f.exists():assert read(f)==json.loads(encode(items))
    else:put(f,items)
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,t) for t in items]):rows.append(future.result())
    put(P(tag+'.done.json'),dict(n=len(rows),at=now()))
    return rows
if __name__=='__main__':
    with P('close.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read('jawwin.json')['win']==9
        run('gate',sorted(inputs()))
