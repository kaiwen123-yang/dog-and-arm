"""I07. Receding-horizon, finite-control-set model of local tangential increments.
It predicts relative responses, not the simulator's hinge parameters. Units m,s,N.
"""
import numpy as np

class Forecast:
    def __init__(self,mode):
        self.mode=mode
        self.action=0.
        self.spread=0.

    def first(self,nominal,old,speed,ft,peak,forward,backward,body_pending,innovation):
        # Six 20 ms steps, actuation begins after the first one.
        # Nominal: one trajectory. Branch: share first two then react to observed release.
        # Shared: common feedback-independent increment on both branches.
        goals=np.clip(nominal+np.array([-.00045,-.00024,0.,.00018,.00036]),-.0016,.00185)
        mass=5.6
        amp=min(3.2,max(0.,-ft-.45))
        releases=[0.] if self.mode=='nominal' else [0.,amp]
        costs=[]
        for unload in releases:
            x=np.full(len(goals),old)
            v=np.full(len(goals),speed)
            y=np.zeros_like(x)
            cost=np.zeros_like(x)
            for j in range(6):
                # No preview in first move. Later feedback is conditional on observing the event.
                ref=goals
                if j>=2 and self.mode=='branch' and unload>0:
                    ref=np.minimum(goals,nominal-.00022*unload)
                if j:x+=np.clip(ref-x,-.00011,.00011)
                delivered=body_pending*(1-np.exp(-.4*j))
                df=-1050.*(x-old+delivered-y)
                force=ft+df+innovation*min(1.,j/5.)
                v+=.02*(-df+unload-42*(v-speed))/mass
                y+=.02*(v-speed)
                # Prefer tracking and avoid excessive speed, force and one-sided reach.
                cost+=.34*((v-.022)/.018)**2+2.4*(np.maximum(0.,v-.034)/.016)**2
                cost+=.65*((x-nominal)/.00065)**2
                cost+=4.*np.maximum(0.,np.abs(force)+max(0.,peak-abs(ft))-5.2)**2
                cost+=np.maximum(0.,(y+x-forward)/.001)**2+np.maximum(0.,(-y-x-backward)/.001)**2
            costs.append(cost)
        worst=np.max(costs,axis=0)
        score=worst+.15*np.mean(costs,axis=0)+.15*((goals-old)/.0004)**2
        self.spread=float(np.ptp(score))
        self.action=float(goals[np.argmin(score)])
        return self.action

