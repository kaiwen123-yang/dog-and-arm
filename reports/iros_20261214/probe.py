"""Retrospective single-trajectory probe. Do not use scores as actuation permission.
Single feature fixed per time point, old pitch cases only for threshold selection.
"""
import json,hashlib,sys,collections
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/root/autodl-tmp/iros-d006-20261212')

def signal(aux,k):
    # At tick k use the three causal, already logged, completed-interval force estimates.
    return float(aux[k-2:k+1,4].mean())
def main():
    rows=[]
    for p in sorted((base/'jobs').glob('*/*/result.json')):
        job=p.parent.parent.name
        tag=p.parent.name
        if not (job.startswith('pitch') and tag=='pitch' or job.startswith(('dom','panel')) and tag=='policy'
            or job.startswith('relief') and tag=='prior'):continue
        r=json.loads(p.read_bytes())
        if r['task']!='pull25':continue
        src=p.parent/'trace.npz'
        assert r['from_zero'] and r['trace']==hashlib.sha256(src.read_bytes()).hexdigest()
        with np.load(src,allow_pickle=False)as z:
            b=int(np.flatnonzero(z['control'][:,3]>=4)[0]);a=z['aux']
        assert b==r['sw']
        rows.append(dict(job=job,tag=tag,root=r['root'],label=r['load'],success=r['full'],calibration=tag=='pitch',
            score={j:signal(a,b+j) for j in (-15,-10,-5,0,5,10) if b+j<len(a)}))
    train=[x for x in rows if x['calibration']];dev=[x for x in rows if not x['calibration']]
    assert len(train)==6 and len(dev)==36 and len({r['root'] for r in train})==2 and len({r['root'] for r in dev})==6
    assert not {r['root'] for r in train}&{r['root'] for r in dev}
    scores=[]
    for t in rows[0]['score']:
        assert all(t in x['score'] for x in rows)
        l=[v['score'][t] for v in train if v['label']=='lo']
        o=[v['score'][t] for v in train if v['label']!='lo']
        sign=1 if np.mean(o)>np.mean(l) else -1
        lo=max(sign*i for i in l);hi=min(sign*i for i in o)
        threshold=(lo+hi)/2
        result=dict(tick=t,sign=sign,signed_threshold_N=threshold,separation_N=hi-lo,calibration_separable=hi>lo)
        for name,group in [('old',train),('dev',dev)]:
            errors=[r['job']for r in group if (r['score'][t]*sign<threshold)!=(r['label']=='lo')]
            result[name]=dict(n=len(group),correct=len(group)-len(errors),errors=errors)
        scores.append(result)
    print(json.dumps(dict(rows=rows,comparison=scores),allow_nan=False))
if __name__=='__main__':main()
