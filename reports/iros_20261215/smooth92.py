"""Causal servo interpolation and later wrist recovery. Unchanged 2ms judge."""
from high92 import *
CHAIN=SOURCES+['src/smooth92.py']
class Smooth(Move):
    qprev=None
    def step(self,m,d):
        mode=self.opt.get('interp',0)
        if mode and self.phase in ('open','hold'):
            u=d.ctrl[16:22]
            bias=d.qfrc_bias[22:28]/m.actuator_gainprm[16:22,0]
            x=u-bias
            if self.qprev is None:
                self.qprev=x.copy()
                self.ramp_step=np.zeros(6)
            if self.k%5==0:
                self.ramp_step=(x-self.qprev)/mode
                self.left=mode
            if getattr(self,'left',0)>0:
                self.qprev+=self.ramp_step
                self.left-=1
            u[:]=self.qprev+bias
        super().step(m,d)
R2=dict(speed=4.2,sync=1.7,cap=18,pinch=4.)
def run_pairs(name,options,cls_extra=()):
    jobs=[task(label,i,o,o.get('motion')) for label,o in options.items() for i in (92,93)]
    return test(name,jobs,['src/smooth92.py',*cls_extra])
if __name__=='__main__':
    with restrict():
        boot(Smooth)
        run_pairs('cadence',{'linear':dict(interp=5),'r2linear':dict(R2,interp=5),'r2late':dict(R2,interp=5,fade=26.)})
        run_pairs('angle',{'r2lo':dict(R2,interp=5,fade=26.,pinch=5.5),
          'r2rate':dict(R2,interp=5,fade=21.,speed=5.5),
          'r2press':dict(R2,interp=5,fade=22.,speed=4.7,cross=2.,pinch=5),
          'ax1':dict(interp=5,sync=2.4,cap=12.,pinch=4.5,speed=5),
          'ax2':dict(interp=5,sync=2.0,cap=16.,pinch=5.5,speed=5.5,fade=26.),
          'ax3':dict(interp=5,sync=2.3,cap=14.,pinch=4.5,speed=4.,cross=2.8,fade=25.)})

