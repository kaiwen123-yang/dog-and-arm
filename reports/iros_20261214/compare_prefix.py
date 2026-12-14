"""How early did two different hinge loads actually produce nonidentical actor inputs?
All indices are relative to the nominal opening-reference switch. Diagnostic only.
"""
import json,sys,hashlib
import itertools
from pathlib import Path
import numpy as np

G=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/root/autodl-tmp/iros-d006-20261212')
def read(job):
    d=G/'jobs'/job/'policy'
    row=json.loads((d/'result.json').read_bytes())
    assert row['from_zero'] and row['task']=='pull25'
    assert hashlib.sha256((d/'trace.npz').read_bytes()).hexdigest()==row['trace']
    with np.load(d/'trace.npz',allow_pickle=False) as f:
        c=f['control']
        arrays=dict(sensors=f['sensor'],proprio=f['sensor'][:,:52],vision=f['image_sha'].reshape(-1,1),
            estimate=c[:,8:15],commands=c[:,-9:],applied=f['applied'],force=f['aux'][:,1:4],
            setpoints=np.c_[f['low'][:,30:46].clip(-1,1),c[:,-7:]],body=f['low'][:,:2],signals=f['signals'])
    return row,arrays
def first(x,y,eps=None):
    n=min(len(x),len(y))
    ids=np.flatnonzero((x[:n]!=y[:n]).any(1) if eps is None else (np.abs(x[:n]-y[:n])>eps).any(1))
    return int(ids[0]) if len(ids) else None
def main():
    out=[]
    for fmt in ['panel41_{}','panel45_{}']+['dom%d_{}_%s'%(n,k) for n in [49,53] for k in ('00','01','10','11')]:
        runs={z:read(fmt.format(z)) for z in ('lo','mid','hi')}
        for l,h in itertools.combinations(runs,2):
            a,x=runs[l];b,y=runs[h];sw=a['sw']
            assert sw==b['sw'] and a['cfg']==b['cfg'] and a['root']==b['root']
            assert a['entry']==b['entry']
            d=dict(left=fmt.format(l),right=fmt.format(h),root=a['root'],sw=sw,low_end_ticks=round(a['steps']/10-sw,1))
            for k in x:
                j=first(x[k],y[k])
                if k=='vision':
                    d['rgbd_equal']=bool(j is None and np.array_equal(x[k],y[k]));continue
                d[k]=None if j is None else j/(10 if k=='signals' else 1)-sw
            for eps in (.01,.1,.3,.5):
                j=first(x['force'],y['force'],eps)
                d['first_axis_diff_gt_'+str(eps)+'_N']=None if j is None else j-sw
            out.append(d)
    print(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
