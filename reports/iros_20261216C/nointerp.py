"""One missing factorial cell. Counterfactual after the 5-arm table, No change to controller code."""
from integrated import Combined,install
from lanes import *
def base(i):return read('receipts/'+i+'.json')
def evaluate(r):
    commoncheck(r)
    original=base(r['id'].replace('noInterp','mix1'))
    assert dict(r['case'],group='mix1',handover='original')==original['case']
    for k in ('prefix','initial','opening','open_steps','contact_trace_sha','decision_sha'):
        assert r[k]==original[k],(k,r['id'])
    assert not r['substep']['n']and r['handoff']['rule']=='residual'
def run():
    src=read('delivery/mix00.plan.json')
    for p,h in src['sources'].items():assert sha(P(p).read_bytes())==h
    assert read('delivery/mix.done.json')['received']==358
    jobs=[];reuse=[]
    for i in range(8):
        for c in read('delivery/mix%02d.plan.json'%i)['jobs']:
            if c['group']!='mix4':continue
            r=base(key(c));alt=base(key(dict(c,group='mix1')))
            if not r['substep']['n']:
                # Inductively, turning off an operation never invoked gives the same actions.
                assert all(r[x]==alt[x]for x in ['contact_trace_sha','decision_sha','opening'])
                reuse.append(key(c))
            else:jobs.append(dict(c,group='noInterp',interpolate=False))
    assert len(jobs)==38 and len(reuse)==26
    jobs.sort(key=lambda c:({'reverse':0,'sustain':1,'release':2}[c['profile']],c['env']['slot']))
    writeplan(P('delivery/noInterp.design.json'),dict(after='full mix4 release-feedback results',reuse=reuse,fresh=list(map(key,jobs))))
    lane('noInterp',Combined,{'noInterpR':jobs[:16],'noInterpS':jobs[16:22],'noInterpL':jobs[22:]},
             ['compliant','surge','admittance','xy_panel','substep','handover','integrated','nointerp'],4,evaluate,install)
if __name__=='__main__':run()
