"""COORD-02 development matrix. Run through boot.py inside this isolated D54 root."""
from pool54 import *
from preflight import verify_pairs,FILES
from guarded import install
from itertools import product
from collections import Counter,defaultdict
import numpy as np
EXTRA=FILES+['src/preflight.py','src/guarded.py','src/pipeline.py','src/boot.py']
BATCHES=('probe_new','ablation','dr','transfer','additional','long_load')
def plans():
    base=('arm','A','D','E','GA','GE')
    twin=('sustain','release')
    # The six variants see each instance together. No test root used for training.
    def panel(group,roots,laws,loads,domains=('both',),tasks=('push25',)):
        return [job(i,p,l,d,a,group) for i,d,a,p,l in product(roots,domains,tasks,loads,laws)]
    return {
      'probe_new':panel('probe_new',(40,44),base,('quiet',*twin,'assist')),
      'ablation':panel('ablation',(41,45,46),
          ('GE','GA','GD','GB','GC','Gellipse','GF','Gno_ik','Gfixed_axes',
           'Gfixed_imp','Gno_return','Gno_delay','Gnominal','Gproxy','Gplain',
           'Gstructured','Gpredict_only','Gno_coord'),('quiet',*twin,'assist')),
      'dr':panel('dr',range(60,64),('arm','GA','GE','Gstructured'),(*twin,'assist'),
                 ('nominal','sensor','physics','both')),
      'transfer':panel('transfer',range(90,94),('p6','arm','GA','GE'),('quiet',*twin),
                       tasks=('push15','pull60')),
      'additional':panel('additional',(42,43,47),base,('quiet',*twin,'resist','reverse','assist')),
      'long_load':panel('long_load',(40,41,42,43,44,45,46,47),('arm','GA','GE'),('constant',))
    }

def setup():
    p=plans()
    assert tuple(p)==BATCHES
    alljobs=sum(p.values(),[])
    ids=[(j['env']['slot'],j['task'],j['dr'],j['law'],j['profile']) for j in alljobs]
    assert len(ids)==len(set(ids)) and all(i[0]>=40 for i in ids)
    assert {k[0] for k in ids}.isdisjoint(range(20,28))
    assert all('.' not in key(j) and '/' not in key(j) for j in alljobs)
    return p

def summarize(name,rows):
    pairs=verify_pairs(rows)
    by=defaultdict(list)
    for r in rows:
        by[(r['task'],r['domain'],r['law'])].append(r)
    table=[]
    for (t,d,l),rs in sorted(by.items()):
        match={(r['env'],r['profile']):r for r in rs}
        roots=sorted({r['env'] for r in rs})
        n=good=early=0
        speeds=[]
        for i in roots:
            if (i,'sustain') not in match or (i,'release') not in match:continue
            a,b=match[(i,'sustain')],match[(i,'release')]
            n+=1
            early+=a['branch'] is None
            good+=int(a['branch'] is not None and a['pass_strict'] and b['pass_strict'])
            if a['window300'] and b['window300']:
                speeds.append([i,a['window300']['peak_speed_deg_s'],b['window300']['peak_speed_deg_s']])
        table.append(dict(task=t,domain=d,law=l,n=len(rs),pass_count=sum(r['pass_strict'] for r in rs),
            causes=Counter(r['failure'] or 'joint_margin' for r in rs if not r['pass_strict']),
            roots=roots,pair_n=n,pair_pass=good,pair_early=early,
            matched_speed300_deg_s=speeds,median_peak_N=float(np.median([r['peak_N'] for r in rs])),
            median_gap_mm=float(np.median([r['tcp_mm'] for r in rs]))))
    return dict(stage=name,pairs=pairs,table=table,count=len(rows),physics_steps=sum(r['steps'] for r in rows),
                strict=sum(r['pass_strict'] for r in rows),at=now())

def main():
    install()
    with restrict():
        for stage in ['legacy','preflight','sensorcheck','recheck','recheck2']:
            assert (ROOT/'delivery'/(stage+'.gate.json')).is_file()
        for row in load('delivery/training.json')['items']:
            assert sha(Path('weights/'+row['name']+'.pt').read_bytes())==row['weight_sha']
        source,parts=stamp(EXTRA+['src/engine.py','src/sense.py','src/experiment.py','src/pool54.py','sources.sha256',
            'parent/feedback.py','parent/pilot.py','parent/scenarios.py'])
        matrix=setup()
        spec=dict(source=source,files=parts,totals={k:len(v) for k,v in matrix.items()},jobs=matrix)
        dest=ROOT/'delivery/matrix.json'
        if dest.exists() and load(dest)!=spec:raise RuntimeError('matrix changed')
        if not dest.exists():save(dest,spec)
        final={}
        for name,jobs in matrix.items():
            print(now(),'begin',name,len(jobs),flush=True)
            if stamp(list(parts))[0]!=source:raise RuntimeError("source revision drift")
            rows=runset(name,jobs,EXTRA)
            summary=summarize(name,rows)
            gate=ROOT/'delivery'/(name+'.gate.json')
            if not gate.exists():save(gate,summary)
            final[name]={k:summary[k] for k in ('count','physics_steps','strict')}
            print(now(),'settled',name,final[name],flush=True)
        save('delivery/complete.json',dict(at=now(),state='drained',batches=final,source=source))
if __name__=='__main__':
    if sys.argv[1:]==['--plan']:
        p=setup()
        print({k:len(v) for k,v in p.items()},sum(map(len,p.values())))
    else:
        try:main()
        except Exception as exc:
            save('delivery/failure.json',dict(at=now(),error=type(exc).__name__,detail=str(exc)[:400]))
            raise

