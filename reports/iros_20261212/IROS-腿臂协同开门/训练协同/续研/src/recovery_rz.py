"""D002 fixed-station simulation recovery on the frozen depth + RZ controller."""
import numpy as np
from recovery_logic import Guard,S


FIELDS=('tick','template_cursor','injected_now','supervisor_state','locked','fresh_image',
        'fit','fit_agrees','vision_delta_m','tcp_est_m','jaw_m','jaw_rate_m_s','jaw_request_m',
        'free_proxy','tracking','contact_risk','remaining_goals','recheck_frames','verify_frames',
        'confirmed_clear','retry_started','vision_x','vision_y','vision_yaw','vision_hx','vision_hy',
        'vision_hz','motion_speed','yaw_rate','free_now','pilot_has_origin')


class Pulse:
    """Single post-filter fault. The propagated estimator itself stays unchanged."""
    def __init__(self,source,owner):
        self.source,self.owner=source,owner

    def __getattr__(self,key):
        return getattr(self.source,key)

    def __call__(self,a,engaged):
        e,valid=self.source(a,engaged)
        owner=self.owner
        tick=self.source.k
        if (engaged and owner.fault is not None and owner.trigger is None and
                tick-owner.engage==owner.fault and owner.phase==2 and owner.nav.obs.armed):
            e=e.copy()
            e[0]+=.022
            owner.injected=tick
        return e,valid


class Recovery:
    def __init__(self,w,s,mode='recover',fault=None,*,factory=None):
        if factory is None:
            from geo_rz import RZ
            factory=RZ
        if mode not in ('hold','legacy','recover') or not (fault is None or
                (type(fault) is int and fault>0)):
            raise ValueError('invalid recovery condition')
        self.mode,self.fault=mode,fault
        self.rz=r=factory(w,s)
        self.nav,self.mp,self.interp=r.nav,r.mp,r.interp
        self.est=r.est
        r.est=Pulse(self.est,self)
        self.g=Guard(mode,self.mp,self.nav.obs.nav.coefs,lambda q:self.nav.wrist.pose(q)[0])
        self.phase=0
        self.engage=self.injected=self.trigger=self.accepted=self.retry=None
        self.start_return=self.remeasured=None
        self.close_floor=None
        self.camera_done=False
        self.retry_pending=False
        self.meas_count=0
        self.frames_after_permit=0
        self._diag=np.zeros(len(FIELDS))

    @property
    def hold(self):
        return bool(self.rz.hold)

    @property
    def sw(self):
        return self.rz.sw

    @property
    def fail(self):
        return self.rz.fail

    def diag(self):
        return self._diag.copy()

    def report(self):
        g=self.g
        return dict(mode=self.mode,fault=self.fault,injected=self.injected,trigger=self.trigger,
                    permit=self.engage,locked=g.locked,lock_reason=g.last_reason if g.locked else None,
                    anchor_tick=g.anchor.tick if g.anchor else None,goals=g.initial_len,
                    start_return=self.start_return,cleared=g.confirmed,remeasured=self.remeasured,
                    accepted=self.accepted,retry=self.retry,events=g.events,
                    depth_frames_after_permit=self.frames_after_permit,depth_solutions=self.meas_count,
                    recheck_frames=g.recheck_frames,verify_frames=g.verify_frames,
                    clearance_scope='fixed base, detached visual pose proxy only',
                    load_evidence='open jaw, rate, tracking, closed-door wrist geometry and FK proxies')

    def _measure(self,a,e,k):
        """Observe from the wrist. Only a stable recheck may update dead reckoning."""
        if a['image'] is None:
            return None,False,0.
        self.frames_after_permit+=int(k>self.engage)
        p=a['p']
        fit=self.est.depth.estimate(p,*a['image'][1:])
        if fit is None or not np.isfinite(fit).all():
            return None,False,0.
        self.meas_count+=1
        delta=float(np.linalg.norm(fit[3:]-e[4:7]))
        yaw=np.arctan2(e[2],e[3])
        agreed=bool(delta<.040 and np.linalg.norm(fit[:2]-e[:2])<.014
                    and abs(fit[2]-yaw)<np.deg2rad(1.5))
        return fit,agreed,delta

    def _resume(self,a,cmd,s,k):
        g=self.g
        prev=np.asarray(s.prior)
        # Replay from the verified historical template position without closing
        # to the smaller pregrasp width. Only template closure can remove the floor.
        if self.phase==2:
            cmd[8]=max(cmd[8],self.close_floor)
        else:
            self.close_floor=None
        if self.retry_pending:
            self.retry_pending=False
            if (self.rz.hold or not s.valid or not s.tracking or not s.free or
                    max(abs(cmd[2:8]-prev[2:8]))>.025 or abs(cmd[8]-prev[8])>.02):
                g.block(k,'retry_join_refused')
                self.rz.hold=True
                return np.r_[0.,0.,prev[2:]]
            self.retry=k
            g.log(k,'retry_started')
        return cmd

    def act(self,a):
        r,g=self.rz,self.g
        k=r.clock
        cursor=int(self.nav.obs.cursor)
        self.phase=int(self.nav.phases[cursor])
        cmd,e,valid=r.act(a)
        p=a['p']
        if self.engage is None and r.engage is not None:
            self.engage=int(r.engage)
            cursor=int(self.nav.obs.switch)
            self.phase=int(self.nav.phases[cursor])
        self._diag=np.zeros(len(FIELDS))
        self._diag[:6]=[k,cursor,k==self.injected,0,g.locked,a['image'] is not None]
        if self.camera_done:
            # The frozen controller has no post-grasp recovery authority.
            if r.hold and self.trigger is None:
                self.trigger=k
                g.block(k,'outside_pregrasp')
            return cmd,e,valid
        if self.engage is not None and self.phase>=3:
            self.camera_done=True
            if r.hold:
                if self.trigger is None:
                    self.trigger=k
                g.block(k,'possible_load')
            return cmd,e,valid
        prior=np.r_[a['executor'][:2],a['prev'][16:]] if k else None
        fit,agree,delta=(self._measure(a,e,k) if self.engage is not None else (None,False,0.))
        checking=g.recovery and g.h.state in (S.REMEASURE,S.VERIFY)
        if checking and agree:
            # A distinct measured exposure supersedes the previous propagated pose.
            e=np.r_[fit[:2],np.sin(fit[2]),np.cos(fit[2]),fit[3:],0.]
            self.est.estimate=e.copy()
            self.est.fresh=True
            self.est.last=k
        s=g.read(k,a,e,valid,delta,prior)
        if self.engage is not None:
            g.contact_risk |= bool(s.tcp<=.055 or (fit is not None and
                np.linalg.norm(g.fk(s.arm)-fit[3:])<=.055))
            if self.trigger is None:
                if k==self.engage:
                    g.arm_start(prior)
                g.append(s,cursor,agree)
                if r.hold:
                    self.trigger=k
                    g.begin(s)
            if g.recovery:
                cmd=g.command(s,agree)
                if self.start_return is None and g.last_reason=='approved_return_step':
                    self.start_return=k
                if self.remeasured is None and g.last_reason=='repeat_full_acceptance':
                    self.remeasured=k
                if g.resumed and not g.locked:
                    self.accepted=k
                    self.retry_pending=True
                    self.close_floor=float(s.prior[8])
                    self.nav.obs.cursor=g.anchor.cursor
                    self.nav.near=0
                    r.last=g.angles(s.prior[2:8])
                    r.offset[:]=0.
                    r.hold=False
                if k==self.trigger:
                    assert np.array_equal(cmd,np.r_[0.,0.,s.prior[2:]])
            elif g.resumed:
                if r.hold:
                    g.block(k,'second_revoke')
                if self.close_floor is not None:
                    cmd=self._resume(a,cmd,s,k)
            if g.locked:
                r.hold=True
                self.camera_done=True
        measured=fit if fit is not None else np.zeros(6)
        self._diag=np.array([k,cursor,k==self.injected,g.h.state.value if g.recovery else 0,
              g.locked,a['image'] is not None,fit is not None,agree,delta,s.tcp,s.jaw,float(p[45]),
              .05+.05*float(a['prev'][22]),s.free,s.tracking,g.contact_risk,
              len(g.path) if g.path is not None else -1,g.recheck_frames,g.verify_frames,
              g.confirmed is not None,self.retry is not None,*measured,s.speed,s.gyro,
              g.clear_history[-1],g.passed_origin],float)
        assert len(self._diag)==len(FIELDS)
        return cmd,e,valid


def build(w,s,job):
    return Recovery(w,s,mode=job['mode'],fault=job.get('fault'))
