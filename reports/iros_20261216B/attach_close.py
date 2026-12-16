"""Read and register every completed close disturbance, without duplicating NPZ buffers."""
from capture_close import *
from collections import Counter
import numpy as np
src=base/'dynamic_close'
def load(p):return json.loads(p.read_bytes())
def check():
    spec=load(src/'plan.json')
    for name,h in spec['files'].items():assert sha(base/'src'/name)==h
    for k,h in spec['signal_hashes'].items():assert sha(base/'signals'/(k+'.json'))==h
    add(src/'plan.json')
    rows=[];by={}
    for t,l in spec['levels'].items():
        if (src/(t+'.verified.json')).exists():add(src/(t+'.verified.json'))
        for k in spec['keys']:
            p=src/(k+'_'+t+'.json')
            if not p.exists():continue
            a=load(p)
            assert a['case']==k and a['tag']==t and a['level']==l
            assert a['inputs_sha']==sha(src/'plan.json')
            ref=load(base/'evidence'/a['reference'])
            assert ref['integration_sha']==a['integration_sha']
            if a['array'] is None:
                assert t=='replay' and a['same_as_reference'] and a['suffix_sha']==ref['suffix_sha']
            else:
                z=src/a['array']; assert sha(z)==a['array_sha']
                with np.load(z,allow_pickle=False) as x:
                    tau=x['external_Nm']
                    kk=np.arange(a['steps'])
                    q=np.clip((kk+1-spec['start'])/spec['ramp'],0.,1.)*l
                    q[kk>=spec['cut']]=0.
                    assert len(x['dense'])==len(kk) and np.allclose(q,tau,rtol=0.,atol=1e-13)
                prior=load(src/(k+'_replay.json'))
                for j in [0,spec['start']]:assert a['marks'][str(j)]==prior['marks'][str(j)]
                add(z)
            add(p)
            rows.append({j:a[j]for j in ['case','tag','steps','level','survived_cut','strict','full','reason','peak_N','end_deg','max_grip_mm']})
    for t in spec['levels']:
        group=[r for r in rows if r['tag']==t]
        by[t]=dict(n=len(group),passed=sum(r['full']for r in group),strict=sum(r['strict']for r in group),
                     cut=sum(r['survived_cut']for r in group),failures=dict(Counter(r['reason']for r in group if not r['full'])))
    complete=len(rows)==24 and (src/'done.json').is_file()
    if complete:add(src/'done.json')
    p=P('delivery/shock.checked.json')
    q=p.with_suffix('.part')
    q.write_text(json.dumps(dict(complete=complete,n=len(rows),steps=sum(r['steps']for r in rows),summary=by,cases=rows),indent=1))
    q.replace(p);print(len(rows),by,flush=True)
    return complete
if __name__=='__main__':
    while True:
        if check():break
        time.sleep(30)
