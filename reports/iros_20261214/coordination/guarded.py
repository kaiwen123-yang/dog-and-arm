"""COORD-02. Engage extra progress only after persistent low-speed resistance.
The uncompensated fallback is the frozen DR01 arm law. Inputs are causal."""
import numpy as np
from collections import deque
from feedback import Feedback
from contact_ik import arc
import control
from control import Coordinator as Original

class Demand:
    def __init__(self):
        self.count=0
        self.steps=0
        self.weight=0.
        self.latch=False

    def next(self,speed,ft,load):
        self.steps+=1
        # Wait out the nominal startup ramp. 14 retained samples = 280 ms of evidence.
        stalled=self.steps>75 and speed<.012 and ft<-.7 and load<3.5
        self.count=min(28,self.count+1) if stalled else max(0,self.count-2)
        if self.count>=14:self.latch=True
        if load>3.9 or speed>.036 or ft>.6:
            self.latch=False
            self.count=0
        goal=float(self.latch)
        self.weight+=float(np.clip(goal-self.weight,-.12,.045))
        return self.weight

class Gated:
    def __init__(self,name,root):
        self.law=name
        self.plan=Original(name[1:],root)
        self.base=Feedback('arm')
        self.demand=Demand()
        self.shift=np.zeros(3)
        self.pose=np.zeros(3)

    def command(self,obs,proxy,dyn,h,lever,R,enabled):
        self.base.advance(proxy,enabled,lever,R)
        f,advance,body,aux=self.plan.command(obs,proxy,dyn,h,lever,R,enabled)
        t,_=arc(obs.pos)
        w=self.demand.next(self.plan.speed,float(t@f),np.linalg.norm(f)) if enabled else 0.
        target=(1-w)*self.base.shift+w*advance
        self.shift+=np.clip(target-self.shift,-.00010,.00010)
        self.pose+=np.clip(w*body-self.pose,-.00011,.00011)
        aux[11]=self.shift@t
        aux[12]=w
        return f,self.shift.copy(),self.pose.copy(),aux

def factory(name,root):
    return Gated(name,root) if name.startswith("G") else Original(name,root)

def install():
    # Only this batch's own worker processes. Original law remains byte-identical.
    control.Coordinator=factory

