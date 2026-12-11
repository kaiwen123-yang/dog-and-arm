"""Exploratory paired analyses. No model selection or changes to the physical success definition."""
from scripts.mm10.recheck import load
from scripts.mm10.bridge import PROOF,BASE
from statistics import median
from collections import Counter
import json, math, re

def interval(k,n):
    z=1.959963984540054
    p=k/n
    return [round((p+z*z/(2*n)+t*z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n),5) for t in (-1,1)]

def grouped(rows):
    d={}
    for k in ('hybrid','visible','estimated','clean'):
        a=[x for name,x in rows.items() if name.startswith(k+'-')]
        assert len({x['draw'] for x in a})==len(a)
        v=sum(x['full_from_start'] for x in a)
        d[k]={'n':len(a),'full':v,'wilson95':interval(v,len(a)),
              'per_task':{t:sum(x['task']==t and x['full_from_start'] for x in a) for t in sorted(set(x['task'] for x in a))},
              'first_failure':Counter(x['failure'] for x in a if x['failure'])}
        if k=='clean':continue
        assert all(rows['estimated-%04d'%x['i']]['draw']==x['draw'] for x in a)
        if k=='estimated':continue
        pulls=[x for x in a if x['task'].startswith('pull')]
        for idx in (1,3):
            for t in ('pull15','pull25'):
                b=[x for x in pulls if x['task']==t]
                for tol in (3,5,7):
                    for high in (False,True):
                        r=[x for x in b if (x['event_log'][idx]['station_error_m']>=tol*.001)==high]
                        peaks=[max(x['peaks_N'][4:6]) for x in r]
                        d[k][f"{t}_{('settle' if idx==1 else 'grasp')}_{('ge' if high else 'lt')}{tol}mm"]=dict(
                            n=len(peaks),median_N=round(median(peaks),4) if peaks else None,
                            above5_5=sum(v>5.5 for v in peaks),above6=sum(v>6 for v in peaks))
    d['same_draw_full']={'hybrid_only':[],'visible_only':[],'both_failed':[]}
    for i in range(128):
        a,b=(rows[f'{k}-{i:04}']['full_from_start'] for k in ('hybrid','visible'))
        if not (a and b):d['same_draw_full']['hybrid_only' if a else 'visible_only' if b else 'both_failed'].append(i)
    d['pilot_nearness']={}
    for k in ['pilot-V1-A-c1','pilot-V2-A-c0']:
        delta=[]
        for i in range(16):
            a,b=[rows[f'{k}-r{r}-test-{i:04}'] for r in (0,1)]
            assert a['draw']==b['draw']
            delta.append((a['nearest_tcp_m']-b['nearest_tcp_m'])*1000)
        d['pilot_nearness'][k]=dict(n=len(delta),r1_closer=sum(x>0 for x in delta),median_paired_reduction_mm=median(delta))
    log=(BASE/'logs/MM09_DAILY.md').read_text()
    m=re.findall(r'容器抽样 ([.0-9]+) 核，GPU ([.0-9]+)%，显存 ([.0-9]+) MiB，剩余盘 ([.0-9]+) GiB',log)
    d['publish_samples']={'n':len(m),'not_time_weighted':True}
    for name,v in zip(['cpu','gpu_percent','vram_MiB','disk_free_GiB'],zip(*m)):
        a=list(map(float,v));d['publish_samples'][name]=dict(median=median(a),minimum=min(a),maximum=max(a))
    return d
if __name__=='__main__':print(json.dumps(grouped(load(PROOF)),indent=2))
