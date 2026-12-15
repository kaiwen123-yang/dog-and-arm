"""Use the previously observed depth drift to request re-seating, never the trial number."""
from settle92 import *
FIXED=SETTLE+['src/gate92.py']
SAFE=dict(C,press=2.4,relax=2.,half=.50)
TIGHT=dict(B,press=1.4,renew=2.55,extra=.8,relax=2.5)
class Depth(Project):
    latched=False;depth_at_entry=None;time_at_entry=None
    def goal(self,phase,xy,yaw,theta,goal):
        opt=self.c.get('adjust',{})
        if phase=='open' and self.decision and not self.latched and self.tm<=4.5:
            if self.contact_z>=opt.get('threshold',1000.) and self.tm>.9:
                self.latched=True;self.time_at_entry=self.tm;self.depth_at_entry=self.contact_z
                self.opt.update(opt['high'])
        return super().goal(phase,xy,yaw,theta,goal)
    def finalize(self,row,flag):
        r=super().finalize(row,flag)
        r.update(depth_mode=self.latched,mode_time=self.time_at_entry,mode_mm=self.depth_at_entry)
        return r

def setup_job(k,i,style='smooth',threshold=1.65,profile=SAFE,path=None):
    opts=dict(interp=5) if style=='smooth' else {}
    j=task(k,i,opts,path)
    return dict(j,adjust=dict(threshold=threshold,high=profile))
def panel_high(n,jobs,more=()):
    return test(n,jobs,FIXED[len(SOURCES):]+list(more))
if __name__=='__main__':
    with restrict():
        boot(Depth)
        # Compare always smoothing for the loaded branch and smoothing only when drift is present.
        panel_high('gate',[setup_job(k,i,style) for k,style in [('smooth','smooth'),('drift','drift')] for i in (92,93,90,111,112)])

