"""Only apply the faster regrasp if the existing slow recovery has not been established already."""
from combined_pull import Hybrid,trial
from lanes import *
class Gated(Hybrid):
    def __init__(self,c):
        super().__init__(c)
        self.allow_extra=None
        self.at_request=None
    def goal(self,phase,xy,yaw,theta,goal):
        ret=super().goal(phase,xy,yaw,theta,goal)
        if self.attack==self.k:
            if self.allow_extra is None:
                # Route by the number of previous grasp-depth corrections. No scene IDs.
                self.allow_extra=self.count<2
                self.at_request=[self.tm,self.angle,self.count,self.err,self.contact_z,self.pace]
            if not self.allow_extra:
                assert not self.adjust_axial and not self.adjust_jaw
                self.micros.pop()
                self.attack=None
        return ret
    def finalize(self,r,flag):
        r=super().finalize(r,flag);r.update(fast_admitted=self.allow_extra,route_request=self.at_request)
        return r
def old(i,p):
    return dict(trial(i,p,2),group='admit')
def design():
    first=[old(i,'sustain')for i in [906,908,901,902,903,904,905,907]]
    reg=[old(i,p) for i in [906,908,901,902,903,904,905,907] for p in ['release','quiet','reverse']]
    return dict(admitA=first,admitB=reg[:6],admitC=reg[6:])
def check(r):
    commoncheck(r)
    # If the decision was not to use a second recovery, the slow branch must be reproduced exactly.
    g='join0'if r['fast_admitted']==False else 'join2'
    src=P('receipts')/(r['id'].replace('admit',g)+'.json')
    if src.exists():
        a=read(src);assert r['digest']==a['digest'] and r['physical_sha']==a['physical_sha']
if __name__=='__main__':lane('admit',Gated,design(),['drive','progress','combined_pull','gate_motion'],4,check)
