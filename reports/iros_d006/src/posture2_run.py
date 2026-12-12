"""Separate D006 combination envelope. Preserve original step, support and gain tests."""
from pathlib import Path
from unittest.mock import patch
import os
import sys
import posture_run as v
from learn import rt, put, read, now, seal

S=Path(__file__).resolve().parent
MODES={'small':(.008,-.004,-.5,.5,.375), 'smallrev':(.008,-.004,-.5,.5,-.375),
       'smallflat':(.008,-.004,-.5,.5,0.), 'plus':(.010,-.004,-1.,1.,1.),
       'minus':(.010,-.004,-1.,1.,-1.), 'flat':(.010,-.004,-1.,1.,0.),
       'yaw':(0.,-.004,-1.,1.,1.)}
NAMES=[f'posture2_{s}_{m}' for s in v.prior.SIDE for m in MODES]


def main(key,d):
    assert __debug__ and d.name==key and not (d/'result.json').exists()
    dec=read(S/'decision.json')
    assert dec['decision_id']=='IROS-D006' and dec['allow_new_dispatch'] and dec['allow_new_physical_jobs']
    assert dec['allowed_simulation_only'] and not dec['real_hardware'] and not dec['formal_tests']
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and v.prior.native.rev==dec['source_commit']
    base=d.parent/'posture_gate/result.json'
    assert read(base)['hpr_qualified']
    spec=dict(decision_sha=rt.sha(S/'decision.json'),single_gate=rt.sha(base),protocol=v.PROTOCOL,
              module=rt.sha(S/'posture_control.py'),collector=rt.sha(v.prior.__file__),
              runner=rt.sha(__file__),scorer=rt.sha(v.__file__))
    with patch.object(v,'MODES',MODES):
        if key=='posture2_gate':
            checks={}
            for k in NAMES:
                folder=d.parent/k
                result=read(folder/'result.json')
                assert result['posture_plan']==rt.sha(folder/'posture_plan.json')
                plan=read(folder/'posture_plan.json')
                assert plan['runner']==spec['runner'] and plan['module']==spec['module']
                checks[k]=v.score(folder,result)
                assert all(result[a]==val for a,val in checks[k].items())
            good={m:all(checks[f'posture2_{s}_{m}']['qualified'] for s in v.prior.SIDE) for m in MODES}
            r=dict(physics_steps=0,training_updates=0,modes=good,checks=checks,
                   qualified=all(good.values()),small_all=all(good[m] for m in ('small','smallrev','smallflat')),
                   targets={m:v.target(m).tolist() for m in MODES},
                   **{m+'_qualified':q for m,q in good.items()})
        else:
            assert key in NAMES
            _,side,mode=key.split('_')
            _,idle=v.parent(side)
            seal(d/'posture_plan.json',dict(spec,side=side,mode=mode,idle=idle['trace'],target=v.target(mode).tolist()))
            with patch.object(v.prior,'Body',v.Body),patch.object(v.prior,'PROTOCOL',v.PROTOCOL),patch.object(v.prior,'command',v.waveform):
                r=v.prior.collect(d,side,mode)
            r.update(idle=idle['trace'],posture_plan=rt.sha(d/'posture_plan.json'))
            r.update(v.score(d,r))
    put(d/'result.json',dict(r,key=key,at=now(),pid=os.getpid(),decision_sha=spec['decision_sha'],
                             runner=spec['runner'],module=spec['module']))


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
