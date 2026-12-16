"""Reuse the 48 paired starts. Change only the duration of the depth trigger."""
from factor import *
from midarc import MidArc
from collections import Counter
prior_root=ROOT.parent/'iros-factor-20261216'
files=sources+['src/extend.py','src/midarc.py','src/reseat.py']
def prior_row(k):
    return read(prior_root/'receipts'/(k+'.json'))
def same(r,b,cols=('initial','opening','prefix','task','profile')):
    for k in cols:assert r[k]==b[k],(r['id'],k)
    assert r['case']['env']==b['case']['env']
class Continuous(MidArc):
    def goal(self,phase,xy,yaw,theta,goal):
        if self.c['monitor'] and phase=='open' and self.decision and not self.latched and self.tm>4.5 and self.contact_z>=self.c['adjust']['threshold']:
            self.latched=True
            self.time_at_entry=self.tm
            self.depth_at_entry=self.contact_z
            self.opt.update(self.c['adjust']['high'])
        return super().goal(phase,xy,yaw,theta,goal)
def audit(r):
    b=prior_row(r['case']['ref'])
    same(r,b)
    if not r['case']['monitor'] or b['depth_mode'] or not r['depth_mode']:
        same(r,b,['digest','physical_sha','trace_sha','contact_trace_sha','failure','pass_strict','steps'])
    if r['case']['monitor'] and r['env']==709:
        old=prior_row('mech'+str(int(r['case']['wheels']))+'extended-pull60-709-both-quiet-p6')
        same(r,old,['digest','physical_sha','trace_sha','contact_trace_sha','failure','pass_strict','steps'])
def make(i,m,ext):
    tag=('newMoving' if m else 'newStill')+f'-pull60-{i}-both-quiet-p6'
    c=prior_row(tag)['case']
    return dict(c,monitor=ext,ref=tag,group=('ext' if ext else 'test')+str(m))
def report(rows):
    out={}
    for m in (0,1):
        pairs=[(prior_row(r['case']['ref']),r) for r in rows if r['case']['wheels']==bool(m)]
        result={}
        for name in ('full','both'):
            ok=lambda r:r['pass_strict'] and (name=='full' or r['off_fingers']==0)
            result[name]=dict(old=sum(ok(a)for a,b in pairs),new=sum(ok(b)for a,b in pairs),
                gain=[b['env']for a,b in pairs if ok(b) and not ok(a)],loss=[b['env']for a,b in pairs if ok(a) and not ok(b)])
        result['changed']=[b['env'] for a,b in pairs if a['digest']!=b['digest']]
        out['rolling' if m else 'station']=result
    return out
if __name__=='__main__':
    with pool.restrict():
        assert read(prior_root/'delivery/closed.json')['verified_new_receipts']==1069
        boot(Continuous)
        seeds=[make(i,m,False)for i in (709,732,737) for m in (0,1)]
        tests=[make(i,m,True)for i in range(701,749) for m in (0,1)]
        random.Random(12161825).shuffle(tests)
        wave('replicate',seeds,files,audit)
        allrows=[]
        for j in range(2):
            a=wave('monitor%d'%j,tests[48*j:48*j+48],files,audit)
            allrows+=list(a.values())
        result=dict(at=now(),stage='monitor',n=len(allrows),results=report(allrows))
        print(result)
        save('delivery/monitor.done.json',result)
