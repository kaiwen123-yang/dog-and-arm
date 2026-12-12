"""Post-hoc drift diagnostics. Re-use only D005 calibration data to set coefficients.
A single set per source and response form. No outcome-dependent switches or extra windows.
"""
import numpy as np, json
import axial as ax

def variants(key):
    row,u,y=ax.series(key)
    X={'time':u['time'][:,None]}
    for k in ax.H:
        S=u[k]
        force=np.diff(np.r_[0.,S])/.02
        X[k+'_linear']=S[:,None]
        X[k+'_time']=np.c_[S,u['time']]
        X[k+'_square']=np.c_[S,np.cumsum(abs(force)*force)*.02]
        X[k+'_dead']=np.cumsum(np.sign(force)*np.maximum(0.,abs(force)-1.))[:,None]*.02
    return row,X,y

def fit(cal):
    weights={}
    for name in cal[0][1]:
        A,B=zip(*[(u[name]/np.sqrt(len(y)),y/np.sqrt(len(y))) for r,u,y in cal])
        weights[name]=np.linalg.lstsq(np.vstack(A),np.concatenate(B),rcond=None)[0]
    return weights

def score(rows,w):
    def errors(r):
        row,x,y=r
        return {k:x[k]@v-y for k,v in w.items()}
    def reduce(rows):
        z=[errors(r)for r in rows]
        a={}
        for k in w:
            e=[v[k]for v in z]
            a[k]=[float(np.mean([abs(r).mean()for r in e])),float(np.mean([abs(r[-1])for r in e])),
                  float(max(abs(r).max()for r in e)),float(np.mean([r[-1]for r in e]))]
        return a
    return dict(n=len(rows),metrics=reduce(rows),by_load={l:reduce([r for r in rows if r[0]['load']==l]) for l in sorted({r[0]['load'] for r in rows})},
        points={r[0]['key']:{k:float(v[-1])for k,v in errors(r).items()} for r in rows})

if __name__=='__main__':
    cal=[variants(f'team{i:02}:team')for i in (0,1,2,9,10,11)]+[variants(f'frozen{i:02}:forward')for i in range(3,9)]
    check=[variants(f'{p}{i:02}_{l}:{tag}')for p,tag,indices in [('stage','team',(8,9,12,13)),('phase','refined',(16,17,20,21))]
        for i in indices for l in ('lo','mid','hi')]
    long=[variants(f'long{i:02}_limited:limited')for i in (3,6)]
    w=fit(cal)
    print(json.dumps(dict(columns=['trajectory_mae_mm','terminal_mae_mm','worst_point_mm','terminal_bias_mm'],
        w={k:v.tolist()for k,v in w.items()},transfer=score(check,w),long=score(long,w),calibration=score(cal,w)),allow_nan=False))
