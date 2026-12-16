"""Audit the additional matched XY panel. Exclude failed setup attempts, no forward dynamics."""
from pathlib import Path as P
import json,hashlib,collections,numpy as np,time,math
from preflight import read,key,verified,sha
from statistics import median
base=P('extra/xy_panel')
def pull():
    reg=read(base/'registry.json')
    assert sha(json.dumps(reg['sources'],sort_keys=True).encode())==reg['build']
    for p,h in reg['sources'].items():assert sha(P(p).read_bytes())==h
    d=collections.defaultdict(dict)
    loaded={}
    for block in reg['jobs']:
        for c in block:
            name=key(c)
            f=base/'receipts'/(name+'.json')
            if not f.exists():continue
            r=read(f)
            assert r['id']==name and r['case']==c and r['build']==reg['build']
            verified(base,r)
            assert sha((base/'decisions'/(name+'.npz')).read_bytes())==r['decision_sha']
            d[(r['env'],r['group'])][r['profile']]=r
    for k,v in d.items():
        if len(v)!=4:continue
        for x in ['release','reverse']:
            assert v[x]['branch']==v['sustain']['branch']
            if v[x]['branch'] is None:assert v[x]['digest']==v['sustain']['digest']
    pairs=[]
    for i in range(1001,1009):
        a,b=d[(i,'fixedgain0')],d[(i,'fixedgain4')]
        for p in ('quiet','sustain','release','reverse'):
            if p not in a or p not in b:continue
            x=a[p];y=b[p]
            assert all(x[k]==y[k]for k in ('initial','prefix','opening','profile','task'))
            assert x['case']['env']==y['case']['env']
            def score(r):
                return dict(full=r['pass_strict'],continuous=r['pass_strict'] and not r['off_fingers'],
                    failure=r['failure'],peak=r['peak_N'],gap=r['tcp_mm'],s=r['open_steps']*.002,
                    offset=r['max_follow_xy_mm'],steps=r['steps'])
            pairs.append(dict(i=i,profile=p,old=score(x),new=score(y),same=x['digest']==y['digest']))
    scores={}
    for p in ('all','quiet','sustain','release','reverse'):
        v=[q for q in pairs if p=='all' or q['profile']==p]
        if not v:continue
        both=[q for q in v if q['old']['full']and q['new']['full']]
        scores[p]=dict(n=len(v),old=sum(q['old']['full']for q in v),new=sum(q['new']['full']for q in v),
              old_cont=sum(q['old']['continuous']for q in v),new_cont=sum(q['new']['continuous']for q in v),
              same=sum(q['same'] for q in v),nshared=len(both),
              gain=[[q['i'],q['profile']]for q in v if q['new']['full'] and not q['old']['full']],
              loss=[[q['i'],q['profile']]for q in v if not q['new']['full'] and q['old']['full']],
              median_peak_diff=median([q['new']['peak']-q['old']['peak'] for q in both])if both else None)
    complete=len(pairs)==32 and (base/'done.json').is_file()
    if complete:assert read(base/'done.json')['n']==64
    data=dict(n=2*len(pairs),complete=complete,steps=sum(r['old']['steps']+r['new']['steps']for r in pairs),
              summary=scores,pairs=pairs)
    tmp=P('delivery/xy_panel.partial');tmp.write_text(json.dumps(data,indent=1,allow_nan=False))
    tmp.replace('delivery/xy_panel.checked.json')
    print('audited',len(pairs),complete,flush=True)
    return complete
if __name__=='__main__':
    while not pull():time.sleep(65)
