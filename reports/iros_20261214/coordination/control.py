"""COORD-01. Single reference output, one law per rollout. No true door state or event flags."""
import numpy as np
from contact_ik import arc,corridor
from impedance import Admittance
from body import Allocator
from prediction import Forecast

LAWS=('A','B','C','D','E','F','ellipse','no_ik','fixed_axes','fixed_imp','no_return',
      'no_delay','nominal','proxy','plain','structured','predict_only','no_coord')
class Coordinator:
    def __init__(self,law,root):
        if law not in LAWS:raise ValueError(law)
        self.law=law
        self.adm=Admittance(law!='fixed_imp',law!='fixed_axes')
        self.alloc=Allocator('A' if law=='no_coord' else law)
        self.mpc=None
        if law not in ('A','B','C','ellipse','D'):
            self.mpc=Forecast({'nominal':'nominal','F':'shared'}.get(law,'branch'))
        self.network=None
        if law in ('plain','structured','predict_only'):
            from learning54 import restore
            self.network=restore(root,'plain' if law=='plain' else 'structured')
        self.shift=np.zeros(3)
        self.force=np.zeros(3)
        self.speed=0.
        self.count=0

    def command(self,obs,proxy,dyn,history,lever,rotation,enabled):
        if not enabled:
            self.alloc.exit()
            self.shift+=np.clip(-self.shift,-.00010,.00010)
            return np.zeros(3),self.shift.copy(),self.alloc.pose.copy(),np.zeros(14)
        self.count+=1
        t,n=arc(obs.pos)
        force=proxy if self.law=='proxy' else dyn
        change=np.zeros(3)
        if self.network:
            corrected,change=self.network(history)
            if self.law!='predict_only':force=corrected
        self.force+=.4*(force-self.force)
        self.speed+=.22*(float(t@obs.velocity)-self.speed)
        ft=float(t@self.force)
        rc=corridor(obs,t,n)
        desired=self.adm.advance(self.force,t,self.speed,not obs.holding)
        spread=0.
        if self.mpc and not obs.holding:
            best=self.mpc.first(t@desired,t@self.shift,self.speed,ft,np.linalg.norm(self.force),
                rc.forward,rc.retract,self.alloc.pending if self.law!='no_delay' else 0.,
                float(np.clip(t@change,-1.,1.)))
            desired+=(best-t@desired)*t
            spread=self.mpc.spread
        if obs.holding:desired*=.25
        desired=self.alloc.allocate(obs,t,n,desired,lever,rotation,rc,ft,self.adm.risk)
        if self.law!='no_ik':desired=rc.clip(desired)
        desired*=min(1.,.00190/max(1.e-9,np.linalg.norm(desired)))
        new=self.shift+np.clip(desired-self.shift,-.00010,.00010)
        new*=min(1.,.00195/max(1.e-9,np.linalg.norm(new)))
        self.shift=self.adm.budget(self.shift,new,self.force)
        aux=np.array([self.speed,ft,self.adm.risk,self.adm.progress,rc.forward,rc.retract,rc.lateral,
            self.adm.energy,self.alloc.projected,self.alloc.pending,t@desired,t@self.shift,spread,t@change])
        return self.force.copy(),self.shift.copy(),self.alloc.pose.copy(),aux

