"""Read-only D006 receipt count. The shared prefix is counted once per original dispatch."""
from n6_check import G, read, sha
import json,ast
from collections import Counter
s=read(G/'status.json')
assert not any(s[k]for k in ('active','pending','waiting','inspect'))
jobs=set(s['complete'])
assert jobs=={p.stem for p in (G/'receipts').glob('*.json')}=={p.name for p in (G/'jobs').iterdir()}
planlist={}
for p in sorted((G/'plans').glob('*.json')):
    x=read(p)
    assert x['decision']==s['decision_sha']==sha(G/'src/decision.json')
    for k in x['tasks']:
        assert k not in planlist
        planlist[k]=p
assert set(planlist)==jobs
t=Counter();source=set();unique=set();alljobs={};last=''
for k in sorted(jobs):
    h=G/'jobs'/k;rec=read(G/'receipts'/(k+'.json'));book=read(h/'result.json');issue=read(h/'issued.json')
    assert rec['job']==k and rec['issued_sha']==sha(h/'issued.json') and rec['result_sha']==sha(h/'result.json')
    assert issue['wave_sha']==sha(planlist[k]) and issue['decision_sha']==s['decision_sha'] and issue['spec_sha']==sha(h/'spec.json')
    assert read(h/'spec.json')==read(planlist[k])['tasks'][k]
    for f in ('physics_steps','training_updates'):
        assert rec[f]==book[f];t[f]+=rec[f]
    if k.startswith('posture') and rec['physics_steps']>0:t['no_contact']+=1
    if k.startswith('tx-train'):
        t['models']+=len(book['models'])
        for name,v in book['models'].items():
            assert v['sha']==sha(h/(name+'.pt')) and book['reload']['verified'][name]['exact']
    if 'rows'in book and book.get('mode')in ('fork','full'):
        assert book['shared_steps']+sum(v['physics_steps']for v in book['rows'])==book['physics_steps']
        for z in book['rows']:
            assert z==read(h/z['id']/'result.json')
            assert z['trace']==sha(h/z['id']/'trace.npz')
            t['from_zero'if z['from_zero']else 'suffix']+=1
            source.add(z['root']);unique.add(z['trace'])
    last=max(last,rec['at'])
    alljobs[k]=rec['result_sha']
for f in ('physics_steps','training_updates'):assert s[f]==t[f]
end=ast.literal_eval((G/'logs/writer.log').read_text().splitlines()[-1])
assert end['action']=='drained'and end['n']==len(jobs)
print(json.dumps(dict(totals=dict(t),distinct_saved_trace_sha=len(unique),unique_roots=len(source),plans=len(set(planlist.values())),
    last_receipt=last,drain=end,decision=s['decision_sha'],receipts=len(alljobs),result_sha=alljobs),allow_nan=False))
