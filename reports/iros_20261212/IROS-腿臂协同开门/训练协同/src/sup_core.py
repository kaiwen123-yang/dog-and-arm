"""Causal, simulation-only revoke branch for the frozen MM10 servo.

This pilot tests an explicitly uncalibrated free-space hypothesis. It is
neither a force sensor nor evidence of safe operation on a real platform.
There are no simulator, teacher, judge, network, or hardware imports here.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
from handoff_supervisor import Supervisor, State as S, Load, Observation, Permits

VARIANTS = ('raw', 'hold', 'remeasure', 'restation')
PUBLIC = ('p', 'prev', 'executor', 'time', 'image', 'image_t')


def visible(o):
    """Copy only the documented MM10 camera, encoder and executor interface."""
    return {k: o[k] for k in PUBLIC}


def revoked(armed, phase, e, valid):
    # 'phase' is an index into the frozen offline motion template.
    return bool(armed and phase <= 3 and
                (not valid or np.linalg.norm(e[:2]) > .014 or
                 abs(np.arctan2(e[2], e[3])) > np.deg2rad(1.5)))


def pack(values):
    return tuple(float(x) for x in values)


def retreat(points):
    """Time-compress only short segments of the applied path in reverse.

    Each chord must stay within .003 of the intervening recorded arm goals
    and the next confirmed receipt must match before advancing again.
    """
    rev = np.asarray(points, dtype=float)[::-1]
    if (rev.ndim != 2 or rev.shape[1] != 6 or len(rev) < 1 or
            not np.isfinite(rev).all() or np.max(abs(rev)) > 1 or
            (len(rev) > 1 and np.max(abs(np.diff(rev, axis=0))) > .025)):
        return None
    i, path = 0, deque()
    while i < len(rev) - 1:
        end = i + 1
        for j in range(i+2, min(len(rev), i+17)):
            if np.max(abs(rev[j]-rev[i])) > .0245:
                break
            if np.max(abs(rev[i:j+1] - np.linspace(rev[i], rev[j], j-i+1))) > .003:
                break
            end = j
        if not np.array_equal(rev[end], rev[i]):
            path.append(rev[end].copy())
        i = end
    return path


@dataclass
class Sample:
    tick: int
    stamp: int | None
    valid: bool
    speed: float
    gyro: float
    xy: np.ndarray
    yaw: float
    handle: np.ndarray
    tcp: float
    jaw: float
    arm: np.ndarray
    arm_speed: float
    free: bool
    tracking: bool
    prior: tuple


class Adapter:
    """Only the encoder FK, actuator calibration and wheel odometry are bound."""
    def __init__(self, variant, offset, scale, coef, fk):
        assert variant in VARIANTS
        self.variant, self.fk = variant, fk
        self.off, self.scale = np.asarray(offset), np.asarray(scale)
        assert self.off.shape == self.scale.shape == (23,)
        assert self.scale[22] > 0 and np.allclose([self.off[22], self.scale[22]], [.05, .05])
        self.coef = np.asarray(coef)
        self.h = Supervisor(closing_sign=-1)
        self.clear_history = deque(maxlen=11)
        self.stamps = deque(maxlen=11)
        self.approach, self.passed_origin, self.last_image = 0, False, None
        self.arm_history, self.path, self.pending = [], None, None
        self.recovery, self.locked, self.resumed = False, False, False
        self.events, self.offset_m, self.station = [], 0., 0
        self.last_reason = None

    def angles(self, x):
        return self.off[16:22] + self.scale[16:22] * np.asarray(x)

    def read(self, tick, public, e, ok, innovation, applied):
        p, estimate = np.asarray(public['p']), np.asarray(e)
        if (p.shape != (52,) or estimate.shape != (8,) or
                not np.isfinite(p).all() or not np.isfinite(estimate).all() or
                abs(public['time']-.02*tick) > 1e-6):
            raise ValueError('invalid sensor or simulation clock')
        if tick:
            if (applied is None or len(applied) != 9 or not np.isfinite(applied).all()
                    or max(abs(np.asarray(applied))) > 1 or
                    not np.array_equal(applied[2:], public['prev'][16:])):
                raise ValueError('missing or mismatched applied receipt')
        prior = pack(applied) if tick else ()
        stamp = None
        if public['image'] is not None:
            stamp = round(public['image_t'] / .02)
            if (abs(public['image_t']-.02*stamp) > 1e-6 or not 0 <= stamp <= tick or
                    (self.last_image is not None and stamp <= self.last_image)):
                raise ValueError('invalid exposure clock')
            self.last_image = stamp
        valid = bool(ok and self.last_image is not None and
                     abs(public['image_t']-.02*self.last_image) < 1e-6 and
                     0 <= tick-self.last_image < 7.5)
        yaw = float(np.arctan2(estimate[2], estimate[3]))
        dist = float(np.linalg.norm(estimate[:2]))
        self.approach = self.approach+1 if valid and dist < .010 and abs(yaw) < np.deg2rad(1) else 0
        self.passed_origin |= self.approach >= 3
        arm, jaw = p[16:22], float(p[22])
        tcp = float(np.linalg.norm(self.fk(arm)-estimate[4:7]))
        speed = float(p[35:39] @ self.coef)
        gyro = float(p[-3:] @ -p[-6:-3])
        requested = self.off[22]+self.scale[22]*prior[-1] if prior else 0.
        # Conservative experimental proxy. No tactile or force sensor available.
        free_now = (valid and min(jaw, requested) > .070 and abs(jaw-requested) < .004
                    and abs(p[45]) < .01 and tcp > .055 and innovation < .040)
        self.clear_history.append(bool(free_now))
        self.stamps.append(stamp)
        free = (len(self.clear_history) == 11 and all(self.clear_history)
                and len({k for k in self.stamps if k is not None}) >= 2)
        tracking = bool(prior and np.max(abs(arm-self.angles(prior[2:8]))) < .12
                        and p[48] < -np.cos(np.deg2rad(5))
                        and max(abs(p[49:52])) < .15
                        and np.max(abs(p[:12] - self.off[:12] -
                                       self.scale[:12]*public['prev'][:12])) < .15)
        return Sample(tick, stamp, valid, speed, gyro, estimate[:2], yaw,
                      estimate[4:7], tcp, jaw, arm, float(max(abs(p[39:45]))),
                      free, tracking, prior)

    def log(self, k, reason, **values):
        if reason != self.last_reason:
            self.events.append(dict(tick=k, reason=reason, **values))
        self.last_reason = reason

    def arm_start(self, applied):
        if applied is None:
            raise ValueError('no prior approach target')
        self.arm_history = [np.asarray(applied[2:8], float).copy()]

    def armed_step(self, applied):
        self.arm_history.append(np.asarray(applied[2:8], float).copy())

    def start(self, sample):
        """Transfer the live servo's first revoked REACH, never an old snapshot."""
        if not sample.prior or not self.arm_history:
            raise ValueError('missing armed prefix')
        if self.recovery or self.resumed:
            self.locked = True
            self.log(sample.tick, 'retry_exhausted')
            return
        self.recovery = True
        self.path = retreat(self.arm_history)
        self.stow = self.arm_history[0]
        # Import the previous tick, station and camera stamp from this episode.
        self.h.state, self.h.station, self.h.last_tick = S.REACH, 0, sample.tick-1
        if sample.stamp is None:
            self.h.stamp = self.last_image
            self.h.have_image = self.last_image is not None
        self.log(sample.tick, 'trigger', free_proxy=sample.free, tracking_proxy=sample.tracking,
                 route_goals=len(self.path) if self.path is not None else None,
                 tcp_est_mm=1000*sample.tcp, jaw_mm=1000*sample.jaw)

    def branch(self, s):
        prev = s.prior
        hold = (0., 0.)+prev[2:]
        if self.locked:
            return hold
        if self.pending is not None:
            if not np.array_equal(np.asarray(prev[2:8], 'f'), np.asarray(self.pending, 'f')):
                raise ValueError('unconfirmed retreat target')
            self.path.popleft()
            self.pending = None
        rx = self.h.state
        can_replan = self.variant == 'restation' and self.station == 0
        if rx is S.RESELECT and not can_replan:
            self.log(s.tick, 'no_more_plans')
            self.locked = True
            return hold
        target = s.xy+self.offset_m*np.array([np.cos(s.yaw), np.sin(s.yaw)])
        original = float(np.linalg.norm(s.xy))
        station_ok = bool(self.passed_origin and original < .014 and abs(s.yaw) < np.deg2rad(1.5))
        if rx is S.REACH:  # first revoke veto, regardless of estimate roundoff
            station_ok = False
        proposal = self.path[0] if self.path else None
        near_stow = bool(self.path is not None and not self.path
                         and np.max(abs(s.arm-self.angles(self.stow))) < .025
                         and s.arm_speed < .05 and s.tcp > .10)
        cleared = self.variant != 'hold' and near_stow and s.free
        permitted = False
        if self.variant != 'hold' and proposal is not None and s.free and s.tracking:
            # Check the measured-to-goal chord again at this tick. A clearance
            # proxy for the hand only. Does not certify whole-body collisions.
            distances = [np.linalg.norm(self.fk(q)-s.handle) for q in
                         np.linspace(s.arm, self.angles(proposal), 4)]
            permitted = bool(min(distances) > .055 and min(distances) >= s.tcp-.012)
        nav = (float(np.clip(1.3*target[0], -.012, .012)),
               float(np.clip(1.5*s.yaw-.3*s.gyro, -.035, .035)))
        obs = Observation(s.tick, s.stamp, s.valid, Load.FREE if s.free else Load.UNKNOWN,
                          float(np.linalg.norm(target)*1000), float(np.rad2deg(s.yaw)),
                          1000*s.speed, float(np.rad2deg(s.gyro)), 1000*s.tcp, 1000*s.jaw)
        permits = Permits(s.tick, self.station+int(rx is S.RESELECT and can_replan),
                          tracking=s.tracking, station_ok=station_ok, stowed_clear=cleared,
                          retract_ok=permitted, arm=pack(proposal) if permitted else None,
                          nav_ok=bool(cleared and self.station == 1 and self.passed_origin
                                      and original < .020 and abs(s.yaw) < np.deg2rad(2)),
                          nav=nav)
        d = self.h.step(prev, obs, permits)
        self.log(s.tick, d.reason, state=d.state.name, station_id=permits.station)
        if d.reason == 'approved_return_step':
            self.pending = proposal
        if d.reason == 'new_plan':
            self.station, self.offset_m = 1, -.006
        if d.state is S.REACH:
            self.resumed, self.recovery = True, False
        if d.state in (S.LOAD_UNKNOWN, S.STOP):
            self.locked = True
        return d.high9
