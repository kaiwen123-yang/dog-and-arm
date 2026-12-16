"""Post-hoc timing diagnosis on old development cases. High-rate contact evidence kept.
The synchronized controller never reads this independent contact log."""
from fresh92 import *
class Balance(Release):
    def __init__(self,c):
        super().__init__(c)
        self.dense=[]
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        k=self.c.get('balance',0.)
        if phase=='open' and k and self.depth>0:
            # Reduce side traction while asking the jaws to slide axially back to centre.
            p=p+.001*k*self.yshift*min(1.,self.depth/3.5)*R[:,1]
        return p,R
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase=='open':
            self.dense.append([self.k-1-self.start,self.contact_z,self.depth,self.opening_delta,self.yshift,
                           c.finger_normal[0],c.finger_normal[1],float(c.both),np.rad2deg(q[-1])])
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        a=np.asarray(self.dense,dtype='<f4');assert len(a)==r['open_steps']
        miss=a[:,7]==0
        assert int(miss.sum())==r['open_steps']-r['both_steps']
        r['off_fingers']=int(miss.sum())
        r['during_return_and_press']=int(np.count_nonzero(miss & (a[:,2]>.05) & (a[:,4]>.05)))
        r['missing_first_last_deg']=[float(a[miss,8].min()),float(a[miss,8].max())] if miss.any() else []
        r['contact_trace_sha']=sha(a.tobytes())
        dest=ROOT/'contacts'/(r['id']+'.npz')
        with dest.with_suffix('.part').open('wb') as f:np.savez_compressed(f,sample=a)
        dest.with_suffix('.part').replace(dest)
        return r
if __name__=='__main__':
    with restrict():
        boot(Balance)
        src=load('delivery/advance.plan.json')['jobs']
        seeds=[j for j in src if j['env']['slot'] in (301,306,307,308,309,310)]
        assert len(seeds)==6
        for group,k in [('record',0.),('relief',.40)]:
            rows=test(group,[dict(j,group=group,balance=k) for j in seeds],FRESH[len(SOURCES):]+['src/guard92.py'])
            phasecheck(rows,'advance')
            if group=='record':
                for r in rows:
                    b=load('receipts/'+r['id'].replace('record-','advance-')+'.json')
                    assert all(r[x]==b[x] for x in ('digest','trace_sha','physical_sha','steps'))

