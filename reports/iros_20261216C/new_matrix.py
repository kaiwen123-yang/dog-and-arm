"""Fresh pull comparisons and failure clock. Disjoint sets for two different development decisions."""
from pathlib import Path as P
import json,itertools
read=lambda p:json.loads(P(p).read_bytes())
def analyze(groups,first,match_grasp):
    out=[];summary={}
    for i in range(first,first+8):
        cases={}
        for g in groups:
            a=[read('receipts/'+g+'-pull60-'+str(i)+'-both-'+k+'-p6.json')for k in ['quiet','sustain','release','reverse']]
            assert len(set(q['prefix']for q in a))==1
            assert a[1]['branch']==a[2]['branch']==a[3]['branch']
            if a[1]['branch']is None:assert len(set(q['digest'] for q in a[1:]))==1
            cases[g]=a
        for j,p in enumerate(['quiet','sustain','release','reverse']):
            b=[cases[g][j]for g in groups]
            assert len({x['initial']for x in b})==1 and all(x['case']['env']==b[0]['case']['env']for x in b)
            assert len({x['prefix']for x in (b if match_grasp else b[1:])})==1
            out.append(dict(slot=i,p=p,state=[dict(ok=x['pass_strict']and not x['off_fingers'],failure=x['failure'],
                missing=x['off_fingers'],angle=x['door_deg'],peak=x['peak_N'],gap=x['tcp_mm'],time_s=x['open_steps']*.002,
                reached_cut=x['branch']is not None,activated=x.get('recovery_trigger',x.get('handoff_to_allocator')),digest=x['digest'])for x in b]))
    for k,tag in enumerate(groups):
        v=[x['state'][k]for x in out]
        summary[tag]=dict(strict=sum(q['ok']for q in v),profiles=[sum(x['state'][k]['ok']for x in out if x['p']==p)for p in ['quiet','sustain','release','reverse']])
    diffs=[]
    for k,tag in enumerate(groups[:-1]):
        net=lambda x:int(x['state'][-1]['ok'])-int(x['state'][k]['ok'])
        changes=[sum(net(y)for y in out if y['slot']==i)for i in range(first,first+8)]
        prob=sum(abs(sum(h*s for h,s in zip(changes,perm)))>=abs(sum(changes)) for perm in itertools.product((-1,1),repeat=8))/256
        label=lambda x:str(x['slot'])+'-'+x['p']
        diffs.append(dict(reference=tag,per_root=changes,p_two_sided=prob,
                          win=[label(x)for x in out if net(x)==1],loss=[label(x)for x in out if net(x)==-1],
                          shared_stream=sum(x['state'][k]['digest']==x['state'][-1]['digest'] for x in out)))
    return dict(order=groups,rows=out,summary=summary,diffs=diffs)
print(json.dumps(dict(admission=analyze(['testFixed','testJoint','testHold','testGate'],1401,True),
    recovery=analyze(['extraBase','extraStart','extraNew'],1501,False)),indent=1,allow_nan=False))
