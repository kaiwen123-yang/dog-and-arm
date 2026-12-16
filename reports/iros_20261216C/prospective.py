"""Paired evaluation on new draws after the single 908 selection. No tuning on these draws."""
import lanes
from lanes import *
from recover_arc import Restart,sample
from shear import Shear,build
from align import separate
class Controller:
    def __new__(cls,c):
        return {'extraBase':Allocation,'extraStart':Restart,'extraNew':Shear}[c['group']](c)
def design():
    spec={}
    for i in range(8):
        k=1501+i
        rng=Random(293201+k)
        c=randomize(getold('pull60',908,'quiet')['case'],k,rng.uniform(1.8,6.1),[1.10,1.42,1.72,1.91,1.31,1.61,2.37,2.05][i])
        e=dict(c['env'],split='prospective_post_908')
        jobs=[]
        for p in PROFILES:
            for g,parent in [('extraBase',c),('extraStart',sample(908,p,0)),('extraNew',build(908,p,4))]:
                jobs.append(dict(parent,profile=p,group=g,env=e))
        rng.shuffle(jobs)
        spec[f'extra{i:02d}']=jobs
    return spec
def check(r):
    commoncheck(r)
    if r['group']=='extraNew':
        old=read('receipts/shear4-pull60-908-both-sustain-p6.json')['case']
        assert dict(r['case'],env=old['env'],group=old['group'],profile=old['profile'])==old
def same_start(rows):
    scores=separate(rows)
    for i in {r['env']for r in rows}:
        block=[r for r in rows if r['env']==i]
        assert len(block)==12 and len({r['initial'] for r in block})==1
        assert all(r['case']['env']==block[0]['case']['env']for r in block)
        for p in PROFILES:
            y={r['group']:r for r in block if r['profile']==p}
            a,b=y['extraNew'],y['extraStart']
            assert a['prefix']==b['prefix'] and a['opening']==b['opening']
            if a['recovery_trigger']is None:assert a['digest']==b['digest']
            else:
                n=a['recovery_trigger'][0]
                with np.load('contacts/'+a['id']+'.npz')as x,np.load('contacts/'+b['id']+'.npz')as z:
                    assert np.array_equal(x['sample'][:n],z['sample'][:n])
    return scores
if __name__=='__main__':
    a=read('delivery/shearA.plan.json')
    assert read('delivery/shearA.verified.json')['uninterrupted']==1
    for name,h in a['sources'].items():assert sha(P(name).read_bytes())==h
    lanes.compare=same_start
    lane('extra',Controller,design(),['align','recover','buffer','recover_arc','progress','shear','prospective'],4,check)
