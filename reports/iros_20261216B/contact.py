"""Causal hand controller for high92.boot(Contact). Inherits the frozen arm and judge.

The body can subclass Contact. Read gates after super().observe for the NEXT step.
No imports of react.py or experiment registries. No simulation at import time.
"""
import math
from collections import deque
import numpy as np
import guard92
from midarc import MidArc
from reseat import ramp, slew


class Contact(MidArc):
    def __init__(self, c):
        self.hand_mode = c['hand']
        self._pull = c['task'] == 'pull60'
        if c['law'] != 'p6' or c['task'] not in ('pull60','push15','push25'):
            raise ValueError('requires a P6 opening task')
        if self.hand_mode not in ('baseline','depth','proposed','noforce'):
            raise ValueError(self.hand_mode)
        self._active_hand = self.hand_mode in ('proposed','noforce')
        if self._pull:
            super().__init__(c)
        else:
            # Reseat.__init__ is intentionally restricted to pull60. Keep task
            # identity, handle selection, arm and recorder genuinely push-side.
            if c['opts'] or c.get('adjust') or c.get('release') or c['length'] <= 0:
                raise ValueError('use the unmodified P6 push template')
            guard92.Balance.__init__(self, c)
            self.old_z = None
            self.angle = self.da = self.dz = self.err = 0.
        self.load_delta = self.load_gate = self.brake_gate = 0.
        self.stall_gate = self.z_forecast = 0.
        self._hx = self._hy = self._hpush = self._ht = 0.
        self._risk = self._speed_now = self._slow_body = 0.
        self._demand = self._recent_pulse = 0.
        self._supply = self._release_peak = self._conflict = 0.
        self._robot_t = (-1.,0.)
        self._median = deque(maxlen=3)
        self._fast = self._rest = None
        self._up = 0
        self._last_pulse = -10.
        self._hlog = dict(features=0, slow_steps=0, increased_steps=0, brake_steps=0,
                          extension_s=None, quiet_window_s=None, force_span_N=None,
                          worst_opposition=0., first={}, peak={}, integrated={})

    def _mark_hand(self, tag, val, threshold):
        x = abs(float(val))
        if x < 1.e-8:
            return
        z = self._hlog
        z['peak'][tag] = max(x,z['peak'].get(tag,0.))
        z['integrated'][tag] = z['integrated'].get(tag,0.) + x*.002
        if x > threshold and tag not in z['first']:
            z['first'][tag] = dict(t_s=(self.k-self.start)*.002, angle=self.angle,
                speed=self.da, z_mm=self.contact_z, predicted_mm=self.z_forecast,
                gap_mm=self.err, increment_N=self.load_delta, load=self.load_gate,
                brake=self.brake_gate, stall=self.stall_gate, value=float(val))

    def _increment(self, time, k):
        # Use the measured force on the hand projected opposite the opening tangent.
        # Positive = resisting. Ignore labels stored at the end of the same packet.
        if self.hand_mode == 'noforce' or k % 10 or not self.ctrl.log:
            return
        packet = self.ctrl.log[-1]
        if int(packet[0]) != k:
            raise RuntimeError('unsynchronised P6 force packet')
        tx,ty = self._robot_t
        f = -tx*float(packet[40])-ty*float(packet[41])
        self._median.append(f)
        if len(self._median)<3:
            return
        v = sorted(self._median)[1]
        self._fast = v if self._fast is None else self._fast+.48*(v-self._fast)
        self._hlog['features'] += 1
        if self._rest is None or time < 1.25:
            self._rest = self._fast if self._rest is None else self._rest+.11*(self._fast-self._rest)
            return
        self.load_delta = self._fast - self._rest
        lo,hi = self._hlog['force_span_N'] or (self.load_delta,self.load_delta)
        self._hlog['force_span_N'] = [min(lo,self.load_delta),max(hi,self.load_delta)]
        # Regrip motion itself changes the force. Do not train the running reference
        # or declare a new external load from its braking and rebound impulses.
        clean = self.depth < .05 and self._recent_pulse <= 0.
        if clean and self.load_gate < .10 and abs(self.load_delta)<.67:
            self._rest += .035*max(-.25,min(.25,self.load_delta))
        self._up = min(6,self._up+1) if clean and self.load_delta>.63 else max(0,self._up-1)
        if self._up >= 3:
            self.load_gate = max(self.load_gate, ramp((self.load_delta-.45)/.90))
            self._supply = max(self._supply,self.load_delta)
        if self.load_gate>.18 and clean and self._supply-self.load_delta>1.0:
            self._release_peak = max(self._release_peak,ramp((self._supply-self.load_delta-.85)/1.25))
        if self._up<2 and (self.load_delta<.40 or not clean):
            self.load_gate *= .977 if not clean else .875
        self._supply *= .984
        if self.load_gate<.025:
            self.load_gate=0.
            self._supply=0.

    def observe(self,m,d,t,q,v,target,phase,c):
        if self._pull:
            super().observe(m,d,t,q,v,target,phase,c)
        else:
            guard92.Balance.observe(self,m,d,t,q,v,target,phase,c)
            if phase=='open':
                self.angle=math.degrees(float(q[self.qid]))
                self.err=float(np.linalg.norm(d.site_xpos[self.hand]-d.site_xpos[self.tcp]))*1000.
                if self.old_z is not None:
                    self.dz+=.04*((self.contact_z-self.old_z)/.002-self.dz)
                self.da+=.02*(math.degrees(float(v[self.dof]))-self.da)
                self.old_z=self.contact_z
        if phase!='open':
            return
        k=self.k-1
        time=(k-self.start)*.002
        a,b=d.site_xpos[self.hand,0]-1.5,d.site_xpos[self.hand,1]+.425
        norm=math.hypot(a,b)
        tx,ty=self._robot_t=(-float(b)/norm,float(a)/norm)
        axis=d.site_xmat[self.tcp].reshape(3,3)[:,2]
        self._conflict=max(0.,min(1.,-float(axis[0]*tx+axis[1]*ty)))
        self._hlog['worst_opposition']=max(self._hlog['worst_opposition'],self._conflict)
        self._speed_now=math.degrees(float(v[self.dof]))
        self._recent_pulse=.22 if self.depth>.05 else max(0.,self._recent_pulse-.002)
        self._increment(time,k)
        # Forecast outward and inward drift separately. Clamp the velocity term
        # to avoid treating a one-sample contact fluctuation as a future dropout.
        self.z_forecast=self.contact_z+.13*max(-5.,min(6.,self.dz))
        self._slow_body+=.004*(self._speed_now-self._slow_body)
        # A 0.5 s speed deficit and approach to the time budget are separate
        # from fast unloading. A slow turn during startup is not a persistent stall.
        remaining=max(.5,54.-time)
        need=min(3.4,max(.85,(60.-self.angle)/remaining)) if self._pull else 1.4
        slow=ramp((need+.12-self._slow_body)/.9)*ramp((time-1.6)/.8)
        self.stall_gate=slew(self.stall_gate,slow,1.8)
        burst=ramp((self._speed_now-self.da-.24)/.82)
        ref=3.6 if self._pull and self.decision else 1.8
        fast=ramp((self._speed_now-ref-.15)/.82)
        self._release_peak*=.991
        self.brake_gate=max(self.brake_gate*.982,burst*max(fast,self._release_peak))
        self._hlog['slow_steps']+=int(self.stall_gate>.5)
        self._hlog['increased_steps']+=int(self.load_gate>.25)
        self._hlog['brake_steps']+=int(self.brake_gate>.25)
        if self._active_hand:
            self._mark_hand('delta_gate',self.load_gate,.25)
            self._mark_hand('brake_gate',self.brake_gate,.25)
            self._mark_hand('stall_gate',self.stall_gate,.5)

    def _late_depth(self):
        # Same measured depth criterion beyond the inherited 4.5 s window,
        # without overriding an in-progress negative-depth recovery.
        if (self.decision and not self.latched and self.low_at is None and self.tm>4.5
                and self.angle<42. and self.contact_z>=self.c['adjust']['threshold']):
            self.latched=True
            self.time_at_entry=self.tm
            self.depth_at_entry=self.contact_z
            self.opt.update(self.c['adjust']['high'])
            self._hlog['extension_s']=self.tm

    def _hand_targets(self):
        # Separate advancing and reseating intervals when the two axes oppose.
        # During a sustained stall use the free intervals between the original
        # pulses to make progress. Do not impose an extra recover-and-hold offset.
        z=self.z_forecast
        u=self.angle
        window=ramp((self.tm-.50)/.4)*(1.-ramp((u-18.)/10.))
        danger=ramp((z-3.04)/.91)
        pressure=max(self.load_gate,ramp((self.dz-.58)/.92)*ramp((z-1.)/1.25))
        risk=max(danger,ramp((self.err-3.92)/.75)*ramp((z-1.55)/1.0))
        risk=max(risk,pressure*ramp((z-1.62)/1.5))
        self._risk=slew(self._risk,risk,6.)
        # Hysteresis retains a turn to advance even if measured speed changes sign.
        conflict=ramp((self._conflict-.55)/.40)
        ready=ramp((self.tm-2.)/1.)
        free=1.-ramp(self.depth/1.6)
        opportunity=ready*conflict*free*(1.-ramp((z-3.00)/.73))
        self._demand=slew(self._demand,self.stall_gate*(1.-self._risk),1.5)
        advance=opportunity*self._demand
        chase=window*ramp((max(self.contact_z,z)-1.80)/1.55)
        base=2.7*chase*(1.-.85*ramp(self.depth/3.5))
        protect=max(base,window*4.45*danger*(1.-.52*ramp(self.depth/3.5)))
        protect*=1.-advance
        # Inward compression is a different failure mode. Follow the displaced
        # handle along -Z instead of issuing another +Z recentering pulse.
        inward=2.*ramp((-z-1.35)/1.70)*(1.-ramp((u-38.)/8.))
        target=protect-inward
        spare=(1.-ramp((self.err-3.8)/.75))*(1.-ramp((z-2.85)/.75))
        after=1.-ramp((u-24.)/8.)
        # A stalled positive axial reference can itself block early progress.
        # Cancel the inherited steady axial trim only in free, nonurgent windows.
        target-=self.ztrim*advance*after
        pull=.58*advance*spare*after
        extra=1.30*self.stall_gate*ramp((u-16.)/9.)*(1.-ramp((u-32.)/6.))
        extra*=free*(1.-ramp((self.err-4.25)/.55))
        # Reduce a forward demand just after an abrupt unloading. If the
        # opposing axis is needed, never simultaneously request extra pulling.
        pull*=1.-self.brake_gate
        if target>.06:
            pull=0.
        return target,extra,pull

    def goal(self,phase,xy,yaw,theta,goal):
        active=self._active_hand and phase=='open' and self.old_z is not None
        if self._pull:
            if active:
                self._late_depth()
            # Preserve a recovery-free interval when repeated 1.45 s
            # pulses have consumed most of the motion in an opposed direction.
            renew=None
            if (active and self.opt.get('renew') and self.step0<0 and self.count>=2
                    and self.tm-self._last_pulse<.72 and self._conflict>.86
                    and self.stall_gate>.4 and self.z_forecast<3.22 and self.err<4.15):
                renew=self.opt['renew']
                self.opt['renew']=1.e6
                if self._hlog['quiet_window_s'] is None:
                    self._hlog['quiet_window_s']=self.tm
            before=self.step0
            try:
                moved=super().goal(phase,xy,yaw,theta,goal)
            finally:
                if renew is not None:
                    self.opt['renew']=renew
            if before>=0 and self.step0<0:
                self._last_pulse=self.tm
        else:
            moved=guard92.Balance.goal(self,phase,xy,yaw,theta,goal)
        if self.hand_mode=='baseline':
            return moved
        if self.hand_mode=='depth':
            # Exact action formula of react.Reaction(probe='depth') on pulls.
            req=0.
            if self._pull and phase=='open' and self.old_z is not None and self.tm>.5:
                window=ramp((self.tm-.50)/.4)*(1.-ramp((self.angle-18.)/10.))
                z_pred=self.contact_z+.13*np.clip(self.dz,0.,6.)
                depth=ramp((z_pred-1.80)/1.55)
                req=window*depth*2.7*(1.-.85*ramp(self.depth/3.5))
            self._hx=slew(self._hx,req,4.)
            if self.start is not None:
                self._mark_hand('axis_mm',self._hx,.01)
            return moved
        axial=side=traction=follow=0.
        if active and self._pull:
            axial,side,traction=self._hand_targets()
        elif active:
            # Push side: yield to a suddenly assisting door before tapering off.
            # Keep the original pushing reference when no speed surge is measured.
            follow=.86*self.brake_gate*ramp((goal-self.angle)/1.5)
        self._hx=slew(self._hx,axial,6.0 if abs(axial)>2.6 else 4.)
        self._hy=slew(self._hy,side,2.)
        self._ht=slew(self._ht,traction if self._hx<.06 else 0.,3.5)
        self._hpush=slew(self._hpush,follow,10. if follow>self._hpush else 2.8)
        if self.start is not None:
            for name,val in (('axis_mm',self._hx),('side_mm',self._hy),
                             ('pull_mm',self._ht),('yield_mm',self._hpush)):
                self._mark_hand(name,val,.01)
        return moved

    def tweak(self,phase,p,R,a):
        if self._pull:
            p,R=super().tweak(phase,p,R,a)
        else:
            p,R=guard92.Balance.tweak(self,phase,p,R,a)
        if phase!='open' and not (phase=='hold' and self._active_hand):
            return p,R
        if self._hx:
            p=p+.001*self._hx*R[:,2]
        if self._hy:
            p=p-.001*self._hy*R[:,1]
        if self._ht or self._hpush:
            tx,ty=self._robot_t
            p=p+.001*((self._ht+self._hpush)*np.array([tx,ty,0.])+
                       self._hpush*.38*np.array([ty,-tx,0.]))
        return p,R

    def finalize(self,r,flag):
        if self._pull:
            r=super().finalize(r,flag)
        elif self.dense:
            r=guard92.Balance.finalize(self,r,flag)
        else:
            r=super(guard92.Balance,self).finalize(r,flag)
            if r['open_steps'] or r['both_steps']:
                raise RuntimeError('nonempty opening lacks its trace')
            sample=np.empty((0,9),dtype='<f4')
            path=guard92.ROOT/'contacts'/(r['id']+'.npz')
            with path.with_suffix('.part').open('wb') as out:
                np.savez_compressed(out,sample=sample)
            path.with_suffix('.part').replace(path)
            r.update(off_fingers=0,during_return_and_press=0,missing_first_last_deg=[],
                     contact_trace_sha=guard92.sha(sample.tobytes()))
        r['contact']=dict(self._hlog,hand=self.hand_mode,has_open=bool(r['open_steps']))
        return r
