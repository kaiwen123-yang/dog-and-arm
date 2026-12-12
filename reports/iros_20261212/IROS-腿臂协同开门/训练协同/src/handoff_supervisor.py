"""MM10 simulation-only high9 supervisor. No simulator, device or policy imports.

Call step once per 20 ms boundary with the LAST APPLIED normalized arm/jaw
target, an observation and independently computed permits for the current tick.
Do not instantiate a new supervisor to clear a latched state mid-episode.
"""
from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite


class State(Enum):
    CANDIDATE = auto()
    VERIFY = auto()
    REACH = auto()
    REVOKE = auto()
    HOLD = auto()
    RETRACT = auto()
    REMEASURE = auto()
    RESELECT = auto()
    CLOSE = auto()
    LOADED = auto()
    LOAD_UNKNOWN = auto()
    STOP = auto()


class Load(Enum):
    UNKNOWN = auto()
    FREE = auto()
    CONFIRMED = auto()


@dataclass(frozen=True)
class Observation:
    tick: int
    image_tick: int | None   # None on prediction-only ticks.  Never repeat a stamp.
    valid: bool
    load: Load
    # All are on-board estimates at this decision, in mm, degrees and seconds.
    target_mm: float         # distance to selected station, not the original station
    heading_deg: float
    speed_mm_s: float
    yaw_rate_deg_s: float
    tcp_mm: float
    jaw_mm: float


@dataclass(frozen=True)
class Permits:
    tick: int
    station: int            # strictly increasing plan ID on reselection
    tracking: bool = False  # actuator tracking, support and estimator health
    station_ok: bool | None = None  # True accepted, False rejected, None not ready
    stowed_clear: bool = False  # arm stowed, still, clear and detached
    reach_ok: bool = False
    retract_ok: bool = False
    close_ok: bool = False
    nav_ok: bool = False
    # An approved step MUST be tied to this exact target, tick, and station.
    arm: tuple | None = None
    nav: tuple | None = None
    close_delta: float = 0.  # nonnegative normalized increment toward closed


@dataclass(frozen=True)
class Decision:
    state: State
    high9: tuple
    reason: str


def finite(x):
    return type(x) in (int, float) and isfinite(x)


def vector(x, n):
    return (type(x) is tuple and len(x) == n and
            all(finite(v) and -1 <= v <= 1 for v in x))


class Supervisor:
    """A single simulation episode. All motion needs a current positive permit."""

    def __init__(self, *, closing_sign):
        # The simulation adapter must check normalization against its own mapping.
        if type(closing_sign) is not int or closing_sign not in (-1, 1):
            raise ValueError("Specify the verified gripper closing direction")
        self.sign = closing_sign
        self.state = State.CANDIDATE
        self.station = -1
        self.last_tick = self.stamp = None
        self.have_image = False
        self.pass_recheck = None
        self.recovery_start = None
        self.dwell = self.frames = self.age = 0

    def step(self, previous, o: Observation, p: Permits | None) -> Decision:
        if not vector(previous, 9):
            self.state = State.STOP
            raise ValueError("No valid applied high9 target. Terminate simulation.")
        hold = (0., 0.) + previous[2:]
        S = State
        s = self.state

        def emit(next_state, reason, cmd=hold):
            if s != next_state:
                self.dwell = self.frames = self.age = 0
            self.state = next_state
            return Decision(next_state, cmd, reason)

        def revoke(reason):
            if s in (S.CLOSE, S.LOADED):
                return emit(S.LOAD_UNKNOWN, reason)
            if s in (S.REACH, S.RETRACT):
                if s is S.REACH:
                    self.recovery_start = o.tick
                return emit(S.REVOKE, reason)
            if s is S.REVOKE:
                return emit(S.HOLD, reason)
            if s is S.VERIFY:
                return emit(S.REMEASURE, reason)
            self.dwell = self.frames = 0
            return emit(s, reason)

        def enough(condition, ticks, frames):
            if not condition:
                self.dwell = self.frames = 0
                return False
            self.dwell += 1
            self.frames += int(fresh)
            return fresh and self.dwell >= ticks and self.frames >= frames

        if s in (S.LOAD_UNKNOWN, S.STOP):
            return emit(s, "latched")
        if (type(o.tick) is not int or o.tick < 0 or
                (self.last_tick is not None and o.tick != self.last_tick+1)):
            return emit(S.LOAD_UNKNOWN if s in (S.CLOSE, S.LOADED) else S.STOP,
                        "broken_control_clock")
        self.last_tick = o.tick
        self.age += 1
        if o.load is Load.UNKNOWN or not isinstance(o.load, Load):
            return emit(S.LOAD_UNKNOWN, "load_unresolved")
        if o.load is Load.CONFIRMED and s not in (S.CLOSE, S.LOADED):
            return emit(S.LOAD_UNKNOWN, "unexpected_contact")
        if s in (S.REVOKE, S.HOLD, S.RETRACT) and o.tick-self.recovery_start >= 100:
            return emit(S.STOP, "recovery_timeout")
        fresh = o.image_tick is not None
        if fresh:
            if (type(o.image_tick) is not int or not 0 <= o.image_tick <= o.tick or
                    (self.stamp is not None and o.image_tick <= self.stamp)):
                self.have_image = False
                return revoke("invalid_or_duplicate_image")
            self.stamp = o.image_tick
            self.have_image = True
        if not self.have_image or o.tick-self.stamp >= 7.5:
            return revoke("stale_image")
        if (o.valid is not True or not all(finite(v) for v in (
                o.target_mm, o.heading_deg, o.speed_mm_s, o.yaw_rate_deg_s,
                o.tcp_mm, o.jaw_mm)) or min(o.target_mm, o.tcp_mm, o.jaw_mm) < 0):
            self.have_image = False
            return revoke("invalid_observation")
        if (not isinstance(p, Permits) or type(p.tick) is not int or p.tick != o.tick or
                type(p.station) is not int or p.station < 0 or p.tracking is not True):
            return revoke("missing_or_stale_permit")
        if s not in (S.CANDIDATE, S.RESELECT) and p.station != self.station:
            return revoke("wrong_station")

        calm = abs(o.speed_mm_s) < 5 and abs(o.yaw_rate_deg_s) < .5
        aligned = o.target_mm < 6 and abs(o.heading_deg) < .65
        lost = o.target_mm > 14 or abs(o.heading_deg) > 1.5 or p.station_ok is not True
        open_free = o.load is Load.FREE and o.jaw_mm > 70
        cleared = open_free and p.stowed_clear is True

        def arm_step():
            if not vector(p.arm, 6):
                return None
            if max(abs(a-b) for a,b in zip(p.arm, previous[2:8])) > .025:
                return None
            return (0., 0.) + p.arm + previous[8:]

        if s is S.RESELECT:
            if not (fresh and cleared and calm and p.station > self.station):
                return emit(s, "request_new_station")
            self.station = p.station
            return emit(S.CANDIDATE, "new_plan")

        if s is S.CANDIDATE:
            if self.station < 0 and fresh and cleared:
                self.station = p.station
            if self.station != p.station or not cleared:
                return emit(s, "wait_for_stowed_plan")
            if aligned and calm and p.station_ok is True and fresh:
                return emit(S.VERIFY, "candidate_only")
            if (p.nav_ok is True and vector(p.nav, 2) and
                    abs(p.nav[0]) <= .07 and abs(p.nav[1]) <= .08):
                return emit(s, "approved_approach", p.nav + previous[2:])
            return emit(s, "await_navigation")

        if s is S.VERIFY:
            if not cleared or lost:
                return emit(S.REMEASURE, "recheck_station")
            if enough(aligned and calm, 51, 11):
                return emit(S.REACH, "station_accepted")
            return emit(s, "station_dwell")

        if s is S.REACH:
            if lost or not calm or not open_free:
                return revoke("reach_condition_lost")
            cmd = arm_step()
            if p.reach_ok is not True or cmd is None:
                return revoke("unapproved_reach_step")
            if enough(o.tcp_mm <= 5 and p.close_ok is True, 11, 3):
                return emit(S.CLOSE, "contact_window")
            return emit(s, "reach", cmd)

        if s is S.REVOKE:
            return emit(S.HOLD, "preserve_applied_target")

        if s in (S.HOLD, S.RETRACT):
            if cleared and calm and fresh:
                return emit(S.REMEASURE, "clear_and_detached")
            cmd = arm_step()
            if not (open_free and calm and p.retract_ok is True and cmd is not None):
                return revoke("withdrawal_not_permitted")
            if s is S.HOLD and not enough(True, 11, 3):
                return emit(s, "wait_after_revocation")
            return emit(S.RETRACT, "approved_return_step", cmd)

        if s is S.REMEASURE:
            if not cleared or not calm or type(p.station_ok) is not bool:
                self.dwell = self.frames = 0
                return emit(s, "verify_clearance")
            inside = not lost and aligned
            if inside != self.pass_recheck:
                self.dwell = self.frames = 0
                self.pass_recheck = inside
            if enough(True, 11, 3):
                if inside:
                    return emit(S.VERIFY, "repeat_full_acceptance")
                return emit(S.RESELECT, "outside_or_unverified")
            return emit(s, "new_observations_required")

        if s is S.CLOSE:
            if self.age > 250 or lost or not calm or p.close_ok is not True or o.tcp_mm > 5:
                return revoke("closure_uncertain")
            if o.load is Load.CONFIRMED:
                if not 12 <= o.jaw_mm <= 35:
                    return revoke("inconsistent_contact")
                if enough(True, 11, 3):
                    return emit(S.LOADED, "confirmed_load")
                return emit(s, "contact_dwell")
            if self.dwell or not finite(p.close_delta) or not 0 <= p.close_delta <= .02:
                return revoke("contact_lost_or_invalid_increment")
            target = previous[8] + self.sign*p.close_delta
            if not -1 <= target <= 1:
                return revoke("jaw_target_out_of_range")
            return emit(s, "close_only", hold[:8] + (target,))

        if s is S.LOADED:
            if (o.load is not Load.CONFIRMED or lost or not calm or o.tcp_mm > 5 or
                    not 12 <= o.jaw_mm <= 35 or p.close_ok is not True):
                return revoke("load_evidence_lost")
            return emit(s, "maintain_load")
        return emit(S.STOP, "invalid_state")
