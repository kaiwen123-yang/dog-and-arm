"""D002 fixed-station second pilot. Smooth applied path, unchanged load vetoes."""
from collections import deque
import numpy as np
from recovery_rz import Recovery, FIELDS
from recovery_logic import Guard
from sup_core import Adapter


def smooth_path(records,scale):
    """Traverse the past polyline by joint arc length and a quintic time law."""
    points=np.array([r.target for r in records[::-1]],float)
    if len(points)<2 or not np.isfinite(points).all() or np.max(abs(points))>1:
        return None
    diff=np.diff(points,axis=0)
    if np.max(abs(diff))>.025:
        return None
    ds=np.max(abs(diff*scale),axis=1)
    along=np.r_[0.,np.cumsum(ds)]
    if along[-1]<=1e-8:
        return None
    valid=np.r_[True,ds>0.]
    for count in (55,60,65):
        t=np.linspace(0.,1.,count+1)
        s=along[-1]*t**3*(10.+t*(-15.+6.*t))
        cmd=np.column_stack([np.interp(s,along[valid],u[valid]) for u in points.T])
        # Preserve endpoints. Round internal corners only inside the old chord bound.
        x=cmd.copy()
        for _ in range(2):
            x[1:-1]=.25*x[:-2]+.5*x[1:-1]+.25*x[2:]
        if np.max(abs(x-cmd))>.003:
            continue
        x[0]=points[0]
        x[-1]=points[-1]
        step=np.diff(x,axis=0)
        if np.max(abs(step))>.018 or np.max(abs(step*scale))>.012:
            continue
        return deque(x[1:].copy())
    return None


class SmoothGuard(Guard):
    def __init__(self,*args,side):
        super().__init__(*args)
        self.side=side
        self.source=None
        self.current_fit=False
        self.view_count=0

    def choose(self,s):
        records=self.records
        self.view_count=sum(r.measured for r in records[:-1])
        # Direct historical depth is always preferred. For push only, the hand
        # may return to an encoder pose that lacked a full view. No acceptance
        # is possible until new wrist measurements there pass the same tests.
        potential=bool(self.side=='push' and self.current_fit and self.view_count>=3 and
                       sum(r.measured for r in records[-26:-1])>=2)
        for propagated in (False,True):
            if propagated and not potential:
                break
            for i in range(len(records)-2,-1,-1):
                r=records[i]
                if r.measured==propagated or s.tick-r.tick<5:
                    continue
                if r.clearance<=max(.110 if propagated else .100,s.tcp+.005):
                    continue
                path=smooth_path(records[i:],self.scale[16:22])
                if path:
                    self.source='prior_FK_multiview' if propagated else 'prior_depth'
                    return r,path
        return None

    def begin(self,s):
        if self.mode!='recover':
            return super().begin(s)
        Adapter.start(self,s)
        if not s.free or self.contact_risk:
            s.free=False
            return
        choice=self.choose(s)
        if choice is None:
            self.block(s.tick,'no_admissible_view_in_budget')
            return
        self.anchor,self.path=choice
        self.stow=self.anchor.target.copy()
        self.initial_len=len(self.path)
        self.log(s.tick,'route',goals=self.initial_len,anchor=self.anchor.tick,
                 cursor=self.anchor.cursor,tcp_mm=float(self.anchor.clearance*1000),
                 source=self.source,prior_fits=self.view_count)

    def command(self,s,fit):
        # A propagated pose is only a proposed viewing position. It must acquire
        # a new depth fit before even the provisional clearance mark is issued.
        if self.source=='prior_FK_multiview' and self.path is not None:
            at_end=not self.path or (len(self.path)==1 and self.pending is not None)
            if at_end and s.stamp is not None and not fit:
                s.tracking=False
        return super().command(s,fit)


class Smooth(Recovery):
    def __init__(self,w,s,mode='recover',fault=None,*,factory=None):
        super().__init__(w,s,mode=mode,fault=fault,factory=factory)
        self.g=SmoothGuard(mode,self.mp,self.nav.obs.nav.coefs,
                           lambda q:self.nav.wrist.pose(q)[0],side=s['side'])
        self.interp_begin=self.interp_end=None

    def _measure(self,a,e,k):
        fit,agree,delta=super()._measure(a,e,k)
        # A post-filter x perturbation must not manufacture a valid view.
        # Test the raw, current wrist solution against the anchored handle
        # and the unchanged original station, independent of the pulse.
        self.g.current_fit=bool(fit is not None and delta<.005 and
            np.linalg.norm(fit[:2])<.006 and abs(fit[2])<np.deg2rad(.65))
        return fit,agree,delta

    def act(self,a):
        k=self.rz.clock
        out=super().act(a)
        if self.start_return is not None and self.interp_begin is None:
            self.interp_begin=k
            self.interp[0]=True
        if (self.interp_begin is not None and self.interp_end is None and
                self.retry is not None and k>=self.retry+10 and self.phase==2):
            self.interp_end=k
            self.interp[0]=False
        return out

    def report(self):
        return dict(**super().report(),anchor_source=self.g.source,prior_fits=self.g.view_count,
                    interp_begin=self.interp_begin,interp_end=self.interp_end,
                    path_law='applied polyline, quintic arc length, 55/60/65 ticks, 2ms arm interpolation')


def build(w,s,job):
    return Smooth(w,s,mode=job['mode'],fault=job.get('fault'))
