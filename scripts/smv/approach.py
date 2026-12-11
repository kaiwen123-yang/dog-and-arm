"""Offline approach station proposals, in metres and radians in one 2-D frame.

Each station is a stationary circular footprint. The swept leaf is a radial
segment thickened isotropically by leaf_half_thickness. No path, arm, leg,
handle, latch, 3-D contact or localization uncertainty is simulated here.
External checks and their provenance must be audited upstream. This module
cannot authenticate receipts, certify safety or count student successes.
"""
import math

from .contract import check, sha


_SOURCES = {"P": "privileged_geometry", "O": "estimated", "O+": "estimated_body"}
_CHECKS = ("reachable", "approach_clear", "escape_clear", "visible")


def _number(x):
    check(type(x) in (int, float) and math.isfinite(x), "finite number required")
    return x


def _xy(point):
    check(isinstance(point, (tuple, list)) and len(point) == 2, "expected XY pair")
    return tuple(map(_number, point))


def sector_distance(hinge, length, initial_rad, sweep_rad, center):
    """Distance to union of all leaf segments, positive sweep counterclockwise."""
    hx, hy = _xy(hinge)
    cx, cy = _xy(center)
    x, y = _number(cx - hx), _number(cy - hy)
    check(_number(length) > 0, "nonpositive door length")
    start = math.remainder(_number(initial_rad), math.tau)
    span = abs(_number(sweep_rad))
    radius = _number(math.hypot(x, y))
    turn = (math.atan2(y, x) - start) * (-1 if sweep_rad < 0 else 1)
    if span >= math.tau or turn % math.tau <= span:
        return max(0.0, radius - length)

    # Outside the angular interval the nearest point lies on a radial edge,
    # including its two endpoints. This also handles a stationary door.
    def edge(angle):
        u, v = math.cos(angle), math.sin(angle)
        t = min(length, max(0.0, x * u + y * v))
        return math.hypot(x - t * u, y - t * v)

    return min(edge(start), edge(start + sweep_rad))


def screen(*, scope, door, candidates, mode, margin, fixed_id=None, risk=None):
    """Return an offline shortlist for fixed, geometry or risk comparison.

    door carries source, hinge, length, initial_rad, sweep_rad, leaf_half_thickness.
    A candidate carries id, center, radius, source, audit_source, audit_sha256
    and the four explicit booleans in _CHECKS. One audit covers all four.
    Risk is an optional externally calibrated failure probability per station.
    Receipt hashes should bind the scene and candidate set in the caller.
    """
    check(scope in _SOURCES and door.get("source") == _SOURCES[scope], "door source")
    source = _SOURCES[scope]
    check(mode in ("fixed", "geometry", "risk"), "invalid mode")
    check((mode == "risk") == (risk is not None), "risk only in risk mode")
    check((mode == "fixed") == (fixed_id is not None), "fixed_id only in fixed mode")
    half = _number(door["leaf_half_thickness"])
    check(half >= 0 and _number(margin) >= 0, "negative thickness or margin")
    rows = {}
    for c in candidates:
        key = c["id"]
        check(type(key) is str and key.strip() and key not in rows, "invalid station ID")
        check(c.get("source") == c.get("audit_source") == source and sha(c.get("audit_sha256")),
              "missing audit or incompatible provenance")
        check(all(type(c.get(k)) is bool for k in _CHECKS), "missing or invalid audit check")
        check(_number(c["radius"]) > 0, "nonpositive body radius")
        distance = sector_distance(door["hinge"], door["length"], door["initial_rad"],
                                   door["sweep_rad"], c["center"])
        gap = _number(distance - c["radius"] - half - margin)
        reasons = [k for k in _CHECKS if not c[k]]
        if gap <= 1e-10:  # reject tangency, including small roundoff
            reasons.append("sweep")
        rows[key] = dict(gap_m=gap, rejected_by=reasons, audit_sha256=c["audit_sha256"])
    check(rows, "empty set of stations")
    feasible = [k for k in rows if not rows[k]["rejected_by"]]
    result = dict(scope=scope, source=source, mode=mode, stations=rows,
                  offline_only=True, student_evidence=False)
    if mode == "fixed":
        check(fixed_id in rows, "unknown fixed station")
        feasible = [fixed_id] if fixed_id in feasible else []
    if mode == "risk":
        check(risk.get("scope") == scope and risk.get("source") == source and
              risk.get("ready") is True and risk.get("calibrated") is True and
              sha(risk.get("calibration_sha256")) and sha(risk.get("model_sha256")),
              "unverified risk model")
        scores = risk["p_failure"]
        check(isinstance(scores, dict) and scores.keys() == rows.keys(), "risk station mismatch")
        for k, value in scores.items():
            check(0 <= _number(value) <= 1, "invalid failure probability")
            rows[k]["p_failure"] = value
        result.update(model_sha256=risk["model_sha256"], calibration_sha256=risk["calibration_sha256"])
    result["selected"] = min(feasible, default=None,
                             key=lambda k: (rows[k].get("p_failure", 0), -rows[k]["gap_m"], k))
    return result
