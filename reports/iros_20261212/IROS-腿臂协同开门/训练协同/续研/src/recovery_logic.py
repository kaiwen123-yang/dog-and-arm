"""D002 fixed-station simulation recovery. No plant state or scoring channels."""
from dataclasses import dataclass
from collections import deque
import numpy as np
from sup_core import Adapter, S


@dataclass
class View:
    tick: int
    cursor: int
    target: np.ndarray
    clearance: float
    measured: bool


def checked_path(records, scale):
    """Replay the applied arm path backwards. Freely skip only short straight chords.

    Limit both normalized step and physical joint step. Pad the motion ends with
    smaller steps to avoid sudden reversals while keeping all jaw commands fixed.
    """
    points = np.asarray([r.target for r in records][::-1],float)
    if (len(points)<2 or not np.isfinite(points).all() or np.max(abs(points))>1 or
            np.max(abs(np.diff(points,axis=0)))>.025):
        return None
    i = 0
    route = deque()
    while i<len(points)-1:
        j=i+1
        for end in range(i+2,min(i+9,len(points))):
            delta=points[end]-points[i]
            if np.max(abs(delta))>.018 or np.max(abs(delta*scale))>.022:
                break
            if np.max(abs(points[i:end+1]-np.linspace(points[i],points[end],end-i+1)))>.003:
                break
            j=end
        delta=points[j]-points[i]
        max_rad=.005 if i<5 or j>=len(points)-5 else .012
        count=int(np.ceil(max(np.max(abs(delta*scale))/max_rad,np.max(abs(delta))/.018)))
        if count:
            route.extend(np.linspace(points[i],points[j],count+1)[1:])
        if len(route)>65:
            return None
        i=j
    return route or None


def select_view(records, scale):
    """A demonstrated viewing pose, never a base motion permit or home pose."""
    if not records:
        return None
    bar=records[-1].clearance
    for i in range(len(records)-2,-1,-1):
        r=records[i]
        if not (r.measured and r.clearance>max(.100,bar+.005) and records[-1].tick-r.tick>=5):
            continue
        route=checked_path(records[i:],scale)
        # Allow 15 ticks to eligibility, 65 moving ticks, 19 for measured
        # settling and an image before the hard t=100 stop. No extensions.
        if route and len(route)<=65:
            return r,route
    return None


class Guard(Adapter):
    """Reuse the unmodified SUP1 release, clearance, support and motion checks."""
    def __init__(self,mode,mp,coef,fk):
        super().__init__('remeasure',mp.offset,mp.scale,coef,fk)
        self.mode=mode
        self.records=[]
        self.anchor=None
        self.initial_len=-1
        self.recheck_frames=0
        self.verify_frames=0
        self.confirmed=None
        self.contact_risk=False
        self.last_fit=None
        self.fit_tick=None
        self.retired=False

    def append(self,s,cursor,measured):
        self.records.append(View(s.tick,int(cursor),np.asarray(s.prior[2:8]),s.tcp,bool(measured)))
        self.armed_step(s.prior)

    def block(self,k,why):
        self.locked=True
        self.log(k,why)

    def begin(self,s):
        super().start(s)
        if self.mode=='hold':
            self.block(s.tick,'old_hold')
            return
        if not s.free or self.contact_risk:
            s.free=False
            return
        if self.mode=='recover':
            selected=select_view(self.records,self.scale[16:22])
            if selected is None:
                self.block(s.tick,'no_admissible_view_in_budget')
                return
            self.anchor,self.path=selected
            self.stow=self.anchor.target.copy()
        else:
            self.anchor=self.records[0]
        if self.path is None:
            self.block(s.tick,'no_continuous_route')
            return
        self.initial_len=len(self.path)
        self.log(s.tick,'route',goals=self.initial_len,anchor=self.anchor.tick,
                 cursor=self.anchor.cursor,tcp_mm=float(self.anchor.clearance*1000))

    def command(self,s,fit):
        """Fresh post-clear depth required on every counted exposure."""
        rx=self.h.state
        if self.contact_risk:
            s.free=False
        at_anchor = self.path is not None and (not self.path or
                      (len(self.path)==1 and self.pending is not None))
        if not self.locked and at_anchor and self.anchor is not None:
            # Static clearance means a measured net retreat at the same base.
            # Neither a plan nor the issuance of the last goal suffices.
            if s.tcp<=self.records[-1].clearance+.005:
                s.tracking=False
        if rx in (S.REMEASURE,S.VERIFY):
            if s.stamp is not None:
                self.fit_tick=s.stamp if fit else None
            s.valid=bool(s.valid and self.fit_tick is not None and
                         0<=s.tick-self.fit_tick<7.5)
            if s.valid and s.stamp is not None:
                self.recheck_frames+=int(rx is S.REMEASURE)
                self.verify_frames+=int(rx is S.VERIFY)
        cmd=super().branch(s)
        if self.h.state is S.REMEASURE and self.last_reason=='clear_and_detached':
            self.confirmed=s.tick
        if self.h.state is S.RESELECT and not self.locked:
            self.block(s.tick,'fixed_station_only')
        if self.h.state is S.REACH and self.resumed:
            assert self.confirmed is not None and self.confirmed-self.records[-1].tick<100
            assert self.recheck_frames>=3 and self.verify_frames>=11 and fit
        return np.array(cmd)
