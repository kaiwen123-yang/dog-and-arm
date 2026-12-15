"""Extract only sampled measurements from a local Git database. No simulation.

python -B trace_samples.py /path/to/evidence/repo | python -B build_motion.py
"""
from hashlib import sha256
from io import BytesIO
import json
import os
import subprocess
import sys
import numpy as np

COMMIT = "a5f0952e902685eb34f3a678d927ac465cc48936"
ROOT = "reports/iros_20261215"
SCENES = {208:['armcontrol','final'],210:['armcontrol','final'],
          403:['armhigh','frozenhigh','revise40'],411:['armhigh','frozenhigh','revise40'],
          93:['earlyfixed','check40'],510:['simultaneous','coordinated']}


def read(path):
    proc.stdin.write(f"{COMMIT}:{path}\n".encode())
    proc.stdin.flush()
    line = proc.stdout.readline().split()
    if len(line) != 3 or line[1] != b'blob':
        raise ValueError(f"Missing local evidence blob at {COMMIT}:{path}")
    b = proc.stdout.read(int(line[2]))
    assert proc.stdout.read(1) == b'\n'
    return b


def arrays(path, keys, sha):
    with np.load(BytesIO(read(path)), allow_pickle=False) as f:
        values = [f[k] for k in keys]
    assert sha256(b''.join(v.tobytes() for v in values)).hexdigest() == sha
    return values[-1].astype(float)


def ints(v):
    return np.rint(1000*np.array(v)).astype(int).tolist()


def collect(group,n):
    root,idx=indices['pull90' if n in (208,210) else 'high']
    key=f'{group}-pull60-{n}-both-quiet-p6'
    r=json.loads(read(f'{root}/receipts/{key}.json'))
    assert idx[key][:4]==[r['id'],r['pass_strict'],r['failure'],r['steps']]
    assert r['applied_peak_Nm']==0 and r['profile']=='quiet'
    d=arrays(idx[key][4],['x','door'],r['trace_sha'])[:r['open_steps']]
    y=arrays(idx[key][5],['sample'],r['physical_sha'])
    assert np.array_equal(d[:,0],np.arange(r['open_steps']))
    op=y[y[:,65]>0]
    q=op[0,4:8]
    w,x,y,z=q/np.linalg.norm(q)
    fwd=np.array([1-2*(y*y+z*z),2*(x*y+z*w)])
    travel=float((op[-1,1:3]-op[0,1:3])@(fwd/np.linalg.norm(fwd)))
    theta=np.degrees(d[:,1])
    out=dict(group=group, key=key, ok=r['pass_strict'], fail=r['failure'],
             events=len(r['events']), total=r['steps']*2, duration=len(d)*2, end=r['door_deg'],
             gap=r['tcp_mm'], force=float(d[:,3].max()), travel_mm=travel*1000,
             miss=r['open_steps']-r['both_steps'], sample=ints(theta[::50]), last=ints(theta[-1]))
    assert not out['ok'] or out['events']==13
    if n in (208,210):
        out['cross']=[int(np.flatnonzero(theta>=a)[0])*2 for a in (35,40)]
    if n==411:
        out['tail']=ints(theta[23000::25])
        out['reach']=[int(np.flatnonzero(theta>=a)[0])*2 if max(theta)>=a else None
                      for a in (58,59.55)]
    if 'contact_trace_sha' in r:
        c=arrays(f"{root}/contacts/{key}.npz",['sample'],r['contact_trace_sha'])
        assert np.array_equal(c[:,0],d[:,0]) and np.allclose(c[:,8],theta,atol=1.e-5,rtol=0.)
        assert np.count_nonzero(c[:,7]==0)==out['miss']
        if n==403:
            last=int(np.flatnonzero(np.diff((c[:,2]>0).astype(int))==-1)[-1])+1
            sel=np.unique(np.r_[np.arange(13500,len(d),5),last,len(d)-1])
            out['focus']=dict(ms=(sel*2).tolist(), values=[ints(v) for v in
                  (d[sel,4],c[sel,1],c[sel,2])],last=last*2, fingers=ints(c[-1,5:7]))
        if out['miss']:
            loss=np.flatnonzero(c[:,7]==0)
            peak=int(np.argmax(d[:,3]))
            assert peak in loss and np.all(c[loss,5]==0) and np.all(np.diff(loss)>1)
            s=np.arange(loss.min()-25,loss.max()+26)
            out['focus']=dict(ms=(s*2).tolist(), values=[ints(v) for v in
                 (d[s,3],c[s,5],c[s,6])], loss=(loss*2).tolist(), peak=peak*2, angle=float(theta[peak]))
    return out,r,theta


def gather():
    for name in ['pull90','high']:
        root=f'{ROOT}/{name}'
        rows=json.loads(read(root+'/index.json'))['rows']
        indices[name]=root,{r[0]:r for r in rows}
    data={}
    for n,groups in SCENES.items():
        traces,receipts,angles=zip(*(collect(g,n) for g in groups))
        assert all(len({r[k] for r in receipts})==1 for k in ('prefix','initial','opening'))
        for a,b in zip(receipts,receipts[1:]):
            case=dict(a['case'],group=b['group'])
            if case['wheels']:
                assert case.get('balance',0)==0.
                case['balance']=.4
            else:
                case.update(wheels=True,posture=True)
            assert case==b['case']
        if n in (208,210):
            marks=[v for row in traces for v in row['cross']]
        elif n==411:
            marks=[v for row in traces for v in row['reach'] if v is not None]
        elif n==403:
            marks=[traces[-1]['focus']['last']]
        else:
            marks=traces[-1]['focus']['loss']
        for row,theta in zip(traces,angles):
            row['exact']=[[t,ints(theta[t//2])] for t in marks if t<row['duration']]
        data[n]=traces
    return dict(commit=COMMIT,scenes=data)


if __name__=='__main__':
    assert __debug__
    indices={}
    env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL='',GIT_TERMINAL_PROMPT='0')
    with subprocess.Popen(['git','-C',sys.argv[1],'cat-file','--batch'],env=env,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        result=gather()
    print(json.dumps(result,separators=(',',':'),allow_nan=False))
