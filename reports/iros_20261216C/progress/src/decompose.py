"""Within the recorded 908 case, isolate the successful controller's wrist and base contributions."""
from lanes import *
from shear import Shear,build
class Isolation(Shear):
    def __init__(self,c):
        super().__init__(c)
        self.label=c['isolate']
        self.trace_ref=[]
        self.index_at=None
        self.after_end=None
        self.mask_at=None
        if self.label.startswith('fix'):
            self.locked=read('receipts/'+key(dict(c,group='splitRecord'))+'.json')['captured']
    def observe(self,m,d,t,q,v,target,phase,c):
        n=len(self.logB)
        super().observe(m,d,t,q,v,target,phase,c)
        if len(self.logB)==n:return
        row=self.logB[-1]
        if self.label=='Record':
            self.trace_ref.append([int(row[0]),*self.u.tolist()])
        if self.shear is None:return
        if self.index_at is None:self.index_at=int(row[0])
        if self.label.startswith('fix'):
            if n>=len(self.locked):
                if self.after_end is None:self.after_end=int(row[0])
                self.u[:]=0.
            else:
                assert int(row[0])==self.locked[n][0]
                self.u[:]=self.locked[n][1:]
                k={'fixAll':4,'fixYaw':2,'fixRoll':1,'fixStop':0}[self.label]
                if self.mask_at is None and np.any(self.u[k:]):self.mask_at=int(row[0])
                self.u[k:]=0.
        if self.label=='liveYaw':self.u[2:]=0.
        if self.label=='liveStop':self.u[:]=0.
        row[15:19]=self.u.tolist()
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r.update(mask_at=self.mask_at,first_switch=self.index_at,exhausted=self.after_end,captured=self.trace_ref)
        return r
def job(label):
    c=build(908,'sustain',4)
    values=list(c['shear'])
    if label=='neutralWrist':values[1]=0.
    if label=='noSide':values[2]=0.
    if label=='noDrive':values[0]=0.
    if label=='oldAllocation':values[3]=False
    return dict(c,group='split'+label,shear=values,isolate=label)
def audit(r):
    base=read('receipts/shear4-pull60-908-both-sustain-p6.json')
    stop=base['recovery_trigger'][0]
    assert r['recovery_trigger']==base['recovery_trigger']and r['prefix']==base['prefix']
    with np.load('contacts/'+r['id']+'.npz')as x,np.load('contacts/'+base['id']+'.npz')as y:
        assert np.array_equal(x['sample'][:stop],y['sample'][:stop])
    label=r['case']['isolate']
    if label in ('Record','fixAll'):
        assert r['digest']==base['digest'] and r['physical_sha']==base['physical_sha']
    if label in ('fixRoll','fixYaw'):
        dim=2 if label=='fixYaw'else 1
        with np.load('decisions/'+r['id']+'.npz')as x,np.load('decisions/'+base['id']+'.npz')as y:
            n=min(len(x['sample']),len(y['sample']))
            for j in (15,23):assert np.array_equal(x['sample'][:n,j:j+dim],y['sample'][:n,j:j+dim])
if __name__=='__main__':
    plans={'splitA':[job('Record')],'splitB':[job(n)for n in ('fixAll','fixYaw','fixRoll','fixStop','liveYaw','liveStop','neutralWrist','noSide','noDrive','oldAllocation')]}
    lane('split',Isolation,plans,['align','recover','buffer','recover_arc','progress','shear','decompose'],4,audit)
