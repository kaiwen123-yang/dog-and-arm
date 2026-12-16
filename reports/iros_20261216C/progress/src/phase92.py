"""Ablate the lag in starting arm interpolation. The delayed treatment only smooths after depth triggers."""
from local92 import *
PHASE=LOCAL+['src/phase92.py']
def alt(j,name):
    return dict(j,group=name,opts=dict(FINAL,interp=5))
def phasecheck(rows,ref):
    for r in rows:
        q=load('receipts/'+ref+'-'+r['id'].split('-',1)[-1]+'.json')
        assert q['case']['env']==r['case']['env']
        assert all(q[k]==r[k] for k in ('prefix','initial','opening'))
    return True
if __name__=='__main__':
    with restrict():
        boot(Release)
        p=load('delivery/frozen-local.json')
        jobs=[alt(j,'advance') for j in p['paired'][1::2]]
        cases=[alt(j,'earlyfixed') for j in load('delivery/unified.plan.json')['jobs'] if j['task']=='pull60']
        cases.append(baseline_push:=dict(cases[-1],task='push25',length=.035,opts={},adjust={},release={}))
        assert baseline_push['env']['slot']==40
        dest=Path('delivery/early.plan.registry.json')
        data=dict(local=jobs,old=cases)
        if not dest.exists():save(dest,data)
        else:assert load(dest)==data
        a=test('advance',jobs,PHASE[len(SOURCES):]);phasecheck(a,'proposed')
        z=test('earlyfixed',cases,PHASE[len(SOURCES):])
        phasecheck([r for r in z if r['task']=='pull60'],'unified')
        before=load(REF/'receipts/repeat-push25-40-nominal-quiet-p6.json')
        assert before['digest']==z[-1]['digest']
        save('delivery/earlyfixed.validated.json',dict(at=now(),control='original P6 push reproduced'))

