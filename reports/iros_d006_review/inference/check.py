"""Run python -B check.py from this folder. Compares against D54 native PyTorch logs."""
import json
import numpy as np
from observer import Observer, ROOT, read_npz
SHA='520d0aa91f29ffb285f61f3d333074171c289a175228078849170ba271f59dff'
def replay(book,o,key):
    o.reset()
    result=[]
    for p,flag,t in zip(book[key+'sensor'],book[key+'interpolated'],book[key+'cursor'],strict=True):
        z=o.step(p[:52],p[52:],flag,int(t) if t>=0 else None)
        if z is not None:
            result.append(np.r_[z['fast_force_N'],z['accumulated_force_N'],z['displacement_mm'],
                                z['previous_displacement_mm'],z['response']])
    return np.array(result)

def check():
    full=read_npz(ROOT/'observations.npz',SHA)
    inputs={k:v for k,v in full.items() if not k.endswith('reference')}
    rows=json.loads((ROOT/'lineage.json').read_bytes())['examples']
    net=Observer()
    results={}
    for item in rows:
        k=item['name']+'.'
        pred=replay(inputs,net,k)
        logged=full[k+'reference'][8:,:9]
        assert logged.shape==pred.shape==(item['stop_exclusive']-item['start'],9)
        err=np.max(abs(pred-logged),axis=0)
        results[k[:-1]]=dict(ticks=len(pred),max_body5_N=float(max(err[:3])),
            max_tx9_N=float(max(err[3:6])),max_integrated_mm=float(max(err[6:8])),
            max_response=float(err[8]),peak_displacement_mm=float(max(pred[:,6])))
        np.testing.assert_allclose(pred,logged,atol=5.e-5,rtol=0)
    k=rows[0]['name']+'.'
    pred=replay(inputs,net,k)
    for n in (9,60,120):
        reduced={j:w[:n] for j,w in inputs.items()}
        np.testing.assert_array_equal(pred[:n-8],replay(reduced,net,k))
    # Malformed inputs break the episode history instead of leaking stale estimates.
    try:net.step(np.ones(52)*np.nan,np.zeros(23),0)
    except ValueError:pass
    else:raise AssertionError('Non-finite values accepted')
    assert not net.buffer and not net.started
    return dict(ticks=sum(z['ticks']for z in results.values()),sources=results,threshold=5.e-5,
                truncated_sequences_equal=True,invalid_resets=True)
if __name__=='__main__':print(json.dumps(check(),indent=2,allow_nan=False))
