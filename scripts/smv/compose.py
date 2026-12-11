"""Small pure functions to use at the command boundary in simulations.
No judge state, teacher actions or elapsed task clock are accepted here.
Callers must audit the sources of proposals and compare against applied commands.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    high9: tuple
    owners: tuple


def _cmd(x):
    limits = (.07, .08) + (1.,)*7
    result = tuple(map(float,x))
    if len(result)!=9 or any(not math.isfinite(a) or abs(a)>b+1e-7 for a,b in zip(result,limits)):
        raise ValueError("invalid high9 proposal")
    return result


def choose(intent, navigation, manipulation, base_mode="joint"):
    """Both modules have already consumed the same current and past observations.
    navigation covers the visible-arm driving posture. No forced zero base.
    Split ownership is a named ablation. Full joint owns all axes after hand-off.
    """
    if base_mode not in ("joint","nav_base"):
        raise ValueError("base mode")
    if intent in ("approach","settle","reacquire"):
        return Command(_cmd(navigation), ("navigation",)*9)
    if intent != "operate":
        raise ValueError("unknown ownership")
    arm = _cmd(manipulation)
    if base_mode=="nav_base":
        return Command(_cmd(navigation)[:2]+arm[2:], ("navigation",)*2+("manipulation",)*7)
    return Command(arm, ("manipulation",)*9)


def arm_path(previous, target, interpolate=True):
    """Ten physical substep targets in actuator-native units before bias.
    Interpolate the six arm channels only. Always on or always off in the first test.
    """
    a,b = tuple(previous),tuple(target)
    if len(a)!=6 or len(b)!=6 or not all(map(math.isfinite,a+b)) or type(interpolate) is not bool:
        raise ValueError("six finite arm targets and one fixed interpolation mode required")
    if not interpolate:
        return (b,)*10
    return tuple(tuple(x+(y-x)*i/10 for x,y in zip(a,b)) for i in range(1,10))+(b,)


@dataclass(frozen=True)
class Permission:
    consecutive: int = 0

    def observe(self, *, fresh, parked, stationary, tcp_aligned, fingers_aligned,
                confidence_ok, required_ticks):
        """Grant pre-closure only while all estimated requirements overlap.
        A failed check revokes immediately. This is not a release command.
        After load transfer use a separately trained grasp/retention decision.
        """
        ok = (fresh,parked,stationary,tcp_aligned,fingers_aligned,confidence_ok)
        if type(required_ticks) is not int or required_ticks<1 or any(type(x) is not bool for x in ok):
            raise ValueError("pre-closure checks must be explicit")
        n = self.consecutive+1 if all(ok) else 0
        return Permission(n),n>=required_ticks
