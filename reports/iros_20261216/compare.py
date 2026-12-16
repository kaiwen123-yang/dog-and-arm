"""Episode-level paired counts and an upper bound for a one-shot choice from the five logged methods."""
import csv, json
from pathlib import Path
from collections import Counter,defaultdict
from math import comb
P=Path(__file__).parent
groups=defaultdict(dict)
methods=['station_feedback','fixed_path_feedback','geometric_trigger','motion_only_trigger','contact_trigger']
for r in csv.DictReader((P/'load_cells.csv').open(encoding='utf-8-sig')):
    k=r['root']+'_'+r['profile']
    assert r['policy'] not in groups[k]
    groups[k][r['policy']]=r
assert len(groups)==96 and all(set(g)==set(methods)for g in groups.values())
def selection(field,subset):
    rows={k:''.join(v[p][field] for p in methods) for k,v in groups.items() if k.startswith(subset)}
    assert all(set(s)<=set('01') and len(s)==5 for s in rows.values())
    counts={p:sum(int(s[i])for s in rows.values())for i,p in enumerate(methods)}
    anypass=sum('1' in s for s in rows.values())
    return dict(n=len(rows),counts=counts,signature_counts=dict(Counter(rows.values())),
        anypass=anypass,headroom=anypass-max(counts.values()),
        discordant={k:v for k,v in rows.items() if len(set(v))>1},
        none=[k for k,v in rows.items() if '1' not in v])
def paired(g,l):
    n=len(g)+len(l)
    return min(1.,2*sum(comb(n,j) for j in range(min(len(g),len(l))+1))/2**n)
t={x:{k or 'all':selection(x,k)for k in ('','push','pull')}for x in ('full','both')}
assert t['full']['all']['headroom']==0
data=dict(methods=methods,results=t)
if (P/'transfer.done.json').exists():
    q=json.loads((P/'transfer.done.json').read_bytes())
    out={}
    for name,v in q['panels'].items():
        out[name]={}
        for method,x in v['pairs'].items():
            for field in ['full','strict']:
                d=x[field];a,b=method.split('_')
                assert v['scores'][a][field]+len(d['gain'])-len(d['loss'])==v['scores'][b][field]
                assert paired(d['gain'],d['loss'])==d['p_exact']
            out[name][method]=dict(gain=x['full']['gain'],loss=x['full']['loss'],
                             uninterrupted_gain=x['strict']['gain'],uninterrupted_loss=x['strict']['loss'])
    data['transfer_checked']=out
if (P/'react.done.json').exists():
    z=json.loads((P/'react.done.json').read_bytes())['pairs']
    assert len(z)==32 and len({(r['root'],r['profile'])for r in z})==32
    for name in ('static','depth','coupled'):
        for r in z:
            k='pull60-'+str(r['root'])+'_'+r['profile']
            assert groups[k]['fixed_path_feedback']['digest']==r['values']['previous']['digest']
    data['early']={}
    for a,b in [('previous','static'),('static','depth'),('depth','coupled')]:
        vals={}
        for field in ['passed','both']:
            delta={str(r['root'])+'_'+r['profile']:int(r['values'][b][field])-int(r['values'][a][field]) for r in z}
            unit={i:sum(v for k,v in delta.items() if k.startswith(str(i)+'_'))for i in range(617,625)}
            vals[field]=dict(episode_changes={k:v for k,v in delta.items() if v},net_by_root=unit)
        data['early'][a+'_to_'+b]=vals
(P/'compare.json').write_text(json.dumps(data,indent=1),encoding='utf8')
print(json.dumps({k:v['all']['signature_counts']for k,v in t.items()}))
