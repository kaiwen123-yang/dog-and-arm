"""Complete the remaining old profile grid for shear4 only. No rerun of the 14 already scored."""
from lanes import *
from shear import Shear,build,check
def check_group(r):
    check(r)
    anchor=read('receipts/shear4-pull60-%d-both-sustain-p6.json'%r['env'])
    assert all(r[k]==anchor[k]for k in ['initial','prefix','opening'])
    if r['profile']!='quiet':
        assert r['branch']==anchor['branch']
        if r['branch'] is None:assert anchor['digest']==r['digest']
if __name__=='__main__':
    assert read('delivery/shear.done.json')['by_group']['shear4']['n']==14
    saved=read('delivery/shearA.plan.json')
    for p,h in saved['sources'].items():assert sha(P(p).read_bytes())==h
    cases=[build(i,p,4)for i in (901,902,903,904,905,907) for p in ('quiet','release','reverse')]
    lane('rest',Shear,{'restA':cases[:9],'restB':cases[9:]},['align','recover','buffer','recover_arc','progress','shear','all_profiles'],3,check_group)
