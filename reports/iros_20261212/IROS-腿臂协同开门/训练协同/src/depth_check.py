"""One-off local check against sparse MM08 train captures. No sim or remote prediction.
Run locally as python -B depth_check.py. Only the read-only extraction runs via ssh d54.
No output file is created. All threshold checks below are single-frame diagnostics only.
"""
import hashlib
import io
import json
import subprocess
from pathlib import Path
import numpy as np
from depth_pose import DepthPose

_READ = r"""
from pathlib import Path
import hashlib,io,json,sys
import numpy as np
base=Path('/root/autodl-tmp/mm08-20261210')
train=(base/'splits/train.json').read_bytes()
assert hashlib.sha256(train).hexdigest()=='7ebfccc672fc5a592c7901867a0cbfbe19bcaf2e6718584ddbe3e9953e36be48'
train=json.loads(train)
out={}
for i in range(520,532):
    key=f'view-{i:04}'
    case=base/'cases'/key
    row=json.loads((case/'result.json').read_text())
    assert train[i]['id']==row['draw']==f'MM08-train-{i:06}'
    assert row['mode']=='capture' and row['split']=='train' and row['origin_tick']==0
    audit=json.loads((base/'audit/views'/f'{key}.json').read_text())
    assert audit['draw']==row['draw']
    stat=(case/'wrist.npz').stat()
    assert audit['state'][-1]==[stat.st_size,stat.st_mtime_ns,stat.st_ino]
    with np.load(case/'wrist.npz',allow_pickle=False) as a:
        # Scoring geometry is separate from all estimator inputs.
        y=a['oracle'][::5]
        ix=np.unique(np.linspace(0,len(y)-1,12).round().astype(int))
        assert np.allclose(a['image_t'][ix],.1*ix,atol=1e-6)
        out[str(i)+'q']=a['proprio'][::5][ix]
        out[str(i)+'z']=a['depth'][ix]
        out[str(i)+'m']=a['depth_valid'][ix]
        out[str(i)+'score']=y[ix][:,[0,1,2,3,6,7,8]]
        out[str(i)+'side']=train[i]['side']
        out[str(i)+'id']=audit['physical']
o=io.BytesIO()
np.savez_compressed(o,**out)
sys.stdout.buffer.write(o.getvalue())
"""


def frames():
    r=subprocess.run(['ssh','-o','BatchMode=yes','d54',
                      'OPENBLAS_NUM_THREADS=1 /root/autodl-tmp/.mm04-py312/bin/python -B -'],
                     input=_READ.encode('ascii'),capture_output=True,timeout=90)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors='replace'))
    with np.load(io.BytesIO(r.stdout),allow_pickle=False) as data:
        seen=set()
        for i in range(520,532):
            root=str(data[str(i)+'id'])
            assert root not in seen
            seen.add(root)
            side=str(data[str(i)+'side'])
            for p,z,m,y in zip(*(data[str(i)+k] for k in ('q','z','m','score')),strict=True):
                yield root,side,p,z,m,np.r_[y[:2],np.arctan2(y[2],y[3]),y[4:]]


def proxy(x):
    return bool(x is not None and np.linalg.norm(x[:2])<.010 and abs(np.rad2deg(x[2]))<1.)


def score(rows):
    detected=[s for s in rows if s['err'] is not None]
    errors=[s['err'] for s in detected]
    return dict(roots=len(set(s['root'] for s in rows)),frames=len(rows),
                detected=len(detected),roots_with_detection=len(set(s['root'] for s in detected)),
                true_geometry_in=sum(s['ok'] for s in rows),
                proxy_in=sum(s['proxy'] for s in rows),
                proxy_wrong=sum(s['proxy'] and not s['ok'] for s in rows),
                missed_in=sum(not s['proxy'] and s['ok'] for s in rows),
                median_p95_max_xy_mm_yaw_deg_handle_mm=(
                    np.quantile(errors,[.5,.95,1.],axis=0).round(5).tolist() if errors else None))


def main():
    rows=[]
    for root,side,p,z,m,target in frames():
        D=DepthPose(side)
        est=D.estimate(p,z,m)
        assert D.estimate(p,z,np.zeros_like(m)) is None
        assert D.estimate(p,np.full_like(z,np.nan),m) is None
        p2=p.copy()
        p2[12:16]=3.
        p2[22:46]=-2.
        p2[49:]=1.
        changed=D.estimate(p2,z,m)
        assert (est is None and changed is None) or np.array_equal(est,changed)
        err=None
        if est is not None:
            delta=est-target
            assert np.isfinite(delta).all()
            err=[1000*np.linalg.norm(delta[:2]),abs(np.rad2deg(delta[2])),
                 1000*np.linalg.norm(delta[3:])]
        rows.append(dict(root=root,side=side,err=err,ok=proxy(target),
                         proxy=proxy(est),near=np.linalg.norm(target[:2])<=.05))
    report={'depth_pose_sha256':hashlib.sha256(Path(__file__).with_name('depth_pose.py').read_bytes()).hexdigest(),
            'scope':'old train 520..531, sparse exposures, single-frame geometry only',
            'all':score(rows)}
    for side in ('pull','push'):
        r=[s for s in rows if s['side']==side]
        report[side]=score(r)
        report[side+'_near']=score([s for s in r if s['near']])
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
