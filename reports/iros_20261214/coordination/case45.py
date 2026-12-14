"""Named development observation. Keep the entire group and all hardware-independent limits."""
from pool54 import *
import numpy as np
def main():
    check()
    selected=[c for c in load('delivery/matrix.json')['jobs']['ablation'] if
              c['env']['slot']==45 and c['profile']=='sustain']
    assert len(selected)==18
    names=[key(c) for c in selected]
    data={}
    for n in names:
        p=ROOT/'receipts'/(n+'.json')
        if not p.exists():raise RuntimeError('not ready '+n)
        r=load(p)
        with np.load(ROOT/'snapshots'/(n+'.npz')) as buf:
            x,d=buf['x'],buf['door']
        assert sha(x.tobytes()+d.tobytes())==r['trace_sha']
        data[r['law']]=(r,x,d)
    ref,rx,rd=data['GA']
    k=int(rd[-1,0])
    result=[]
    for name,(r,x,d) in data.items():
        activation=np.flatnonzero(x[:,70]>1.e-4)
        m=min(len(x),len(rx))
        changed=np.flatnonzero(np.any(rx[:m,52:58]!=x[:m,52:58],axis=1))
        rows=d[d[:,0]==k]
        result.append(dict(law=name,entry=r['id'],failure=r['failure'],strict=r['pass_strict'],
            peak_N=r['peak_N'],tcp_mm=r['tcp_mm'],door_deg=r['door_deg'],steps=r['steps'],
            duration_s=r['steps']*.002,delay_ms=r['case']['env']['delay']*20,
            trigger_step=int(x[activation[0],0]) if len(activation) else None,
            first_request_diff_from_GA=int(x[changed[0],0]) if len(changed) else None,
            same_opening_time=r['opening']==ref['opening'],
            same_initial=r['initial']==ref['initial'],body_requested=int(np.any(x[:,55:58]!=0,axis=1).sum()),
            at_GA_end=dict(angle_deg=float(np.rad2deg(rows[0,1])),tcp_mm=float(rows[0,4])) if len(rows) else None))
    out=dict(scope='one development start, fixed delayed observation, sustained load',case=ref['case']['env'],
             relative_GA_end_step=k,pass_count=sum(x['strict'] for x in result),n=len(result),results=result)
    save(ROOT/'delivery/diagnostic45.json',out)
    print(now(),out['n'],out['pass_count'])
    for y in result:print(y['law'],y['strict'],y['failure'],round(y['door_deg'],3),round(y['tcp_mm'],6),
                          round(y['duration_s'],3),y['trigger_step'],y['body_requested'],y['at_GA_end'])
if __name__=='__main__':main()

