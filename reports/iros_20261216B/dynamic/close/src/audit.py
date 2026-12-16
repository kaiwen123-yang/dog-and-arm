"""Independent post-hoc audit of recorded trajectories. No simulation or controller imports."""
import sys,hashlib,json,csv,io
from pathlib import Path
import numpy as np
from collections import Counter
def load(p):return json.loads(p.read_bytes())
def verify(root):
    data=root/'evidence'
    opens={f.name[:-10]:load(f) for f in data.glob('*_open.json')}
    assert len(opens)==12
    digests=set()
    steps=0
    for k,row in opens.items():
        assert row['ready'] and row['case']==k and row['both'] and row['arm_margin_rad']>=0
        src=data/row['array']
        assert hashlib.sha256(src.read_bytes()).hexdigest()==row['array_sha']
        steps+=row['steps']
        with np.load(src,allow_pickle=False) as z:
            assert hashlib.sha256(z['integration'].tobytes()).hexdigest()==row['integration_sha']
            assert len(z['contact'])==row['open_steps']
            assert np.sum(z['contact'][:,7])==row['both_steps']
            assert all(np.isfinite(z[v]).all() for v in z.files)
            assert len(row['events'])==7 and row['events'][-1]['phase']=='hold'
    rows=[]
    for f in sorted(data.glob('*.json')):
        row=load(f)
        if 'suffix_sha' not in row:continue
        k=row['case'];before=opens[k]
        assert row['integration_sha']==before['integration_sha'] and row['open_to_close_prefix']==before['prefix_sha']
        src=data/row['array']
        assert hashlib.sha256(src.read_bytes()).hexdigest()==row['array_sha']
        with np.load(src,allow_pickle=False) as z:x,y=z['dense'],z['film']
        assert x.shape==(row['steps'],24) and y.shape[1]==61
        assert np.array_equal(y[:,0],np.arange(0,len(x),10))
        assert np.allclose(np.degrees(y[:,33].astype('f8')),x[::10,1],atol=.00001,rtol=0)
        assert np.isfinite(x).all() and np.isfinite(y).all() and abs(x[0,1]-row['start_deg'])<1e-8
        i=len(rows);missing=np.flatnonzero((x[:,0]<2)&(x[:,5:7].min(axis=1)<=.01))
        assert missing.tolist()==row['missing_steps']
        close=x[:,0]==0;held=x[:,0]<2
        work=float((x[:,16]*np.diff(np.radians(np.r_[x[:,1],row['end_deg']])))[close].sum())
        assert abs(work-row['contact_work_J'])<1e-7
        passed=row['full'] or row['release_only_ok']
        if passed:
            assert not row['reason'] and len(row['events'])==(6 if row['mode']=='free' else 8)
            assert np.min(x[:,14])>=0 and np.max(x[:,9])<5
            assert np.max(x[x[:,0]>=3,7])<=.01
            assert np.all(x[-1500:,0]==7) and np.max(x[-1500:,23])<.025 and np.max(x[-1500:,21])<.005
            assert np.min(x[-1500:,13])>=1 and np.max(abs(x[-1500:,22]))<.5
            assert np.max(x[-1500:,10])<=20 and np.max(x[-1500:,11])<=2
            if row['full']:
                assert row['mode']!='free' and np.any(close) and row['contact_work_J']>0
                assert np.max(x[held,3])<=5 and np.max(x[held,4])<=6
                assert np.min(x[close][-75:,5:7])>.01 and np.max(abs(x[close][-75:,1]))<=2
                hold=x[x[:,0]==1][-250:]
                assert len(hold)==250 and np.min(hold[:,5:7])>.01 and np.max(abs(hold[:,1]))<=2
                assert np.min(hold[:,8])>=12 and np.max(hold[:,8])<=35 and np.max(abs(hold[:,2]))<np.degrees(.01)
                assert np.max(abs(x[x[:,0]>=3,1]))<=2 and np.max(abs(x[-1500:,2]))<np.degrees(.01)
                assert abs(row['end_deg'])<=2
                assert row['strict']==(not len(missing) and before['open_steps']==before['both_steps'] and np.max(x[:,4])<=6)
        digests.add(row['suffix_sha'])
        steps+=len(x)
        after=x[x[:,0]>=3]
        z=dict(case=k,variant=row.get('variant',row['mode']),mode=row['mode'],full=int(row['full']),strict=int(row['strict']),
            released=int(row['release_confirmed']),passive_ok=int(row['release_only_ok']),
            reason=row['reason'] or '',last=row['last'],start_deg=x[0,1],end_deg=row['end_deg'],min_deg=x[:,1].min(),
            n_held=sum(held),missing=len(missing),close_s=sum(close)*.002,suffix_s=len(x)*.002,
            body_mm=row['body_mm'],net_peak_N=x[:,4].max(),held_gap_mm=row['max_grip_mm'],
            hinge_work_J=work,free_s=len(after)*.002,free_span_deg=np.ptp(after[:,1]) if len(after) else None,
            integration=row['integration_sha'],digest=row['suffix_sha'])
        rows.append(z)
    stats=dict(prefixes=len(opens),prefix_steps=sum(r['steps'] for r in opens.values()),branches=len(rows),
       distinct_digest=len(digests),steps=steps,max_bytes=max(p.stat().st_size for p in data.iterdir()))
    assert stats['max_bytes']<20_000_000
    b=io.StringIO()
    w=csv.DictWriter(b,list(rows[0]))
    w.writeheader();w.writerows(rows)
    print(json.dumps(stats),file=sys.stderr)
    sys.stdout.write(b.getvalue())
if __name__=='__main__':
    assert __debug__
    verify(Path.cwd())
