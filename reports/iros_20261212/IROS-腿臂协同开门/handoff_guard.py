"""MM10 simulation log diagnostics. No model, simulator, hardware or oracle inputs.

Run 'python -B handoff_guard.py' for the deterministic unit checks.
The clock and no-image propagation assumptions match the recorded MM10 ABI only.
"""
import numpy as np


def scores(prefix, anchor=(150, 250)):
    """Input is trace[:proposal+1,3:13]. Lower scores indicate smaller discrepancies.

    Use only frame validity, age, handle innovation, and estimated station/yaw.
    A proposal is the first rising edge of the original on-board permission.
    """
    a = np.asarray(prefix, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 10 or len(a) <= anchor[1]:
        raise ValueError("Expected a complete 50 Hz prefix through the candidate")
    ok, age, innovation, x, y, s, c = a[:, :7].T
    if not np.isfinite(a[:, :7]).all() or not np.all(ok == 1):
        raise ValueError("Invalid observations must be reacquired")
    if not np.allclose(age, np.arange(len(a)) % 5 * .02, atol=1e-6):
        raise ValueError("Unsupported capture cadence")
    angle = np.arctan2(s, c)
    d = np.diff(angle, prepend=angle[0])
    d = np.arctan2(np.sin(d), np.cos(d))
    # On a prediction-only tick the original filter performs
    #   r[t] = R(d[t]) (r[t-1] - [u[t],0]).
    # Undo the rotation to extract the modeled forward travel.
    u = np.r_[0., x[:-1] - np.cos(d[1:])*x[1:] - np.sin(d[1:])*y[1:]]
    # An image tick mixes in an unlogged visual prediction. Causal zero-order hold.
    d[5::5] = d[4:-1:5]
    u[5::5] = u[4:-1:5]
    theta = -np.cumsum(d)
    C, S = np.cos(theta), np.sin(theta)
    path = np.cumsum(np.column_stack((u*C, u*S)), axis=0)
    early = slice(anchor[0], anchor[1]+1, 5)
    target = path + np.column_stack((x*C-y*S, x*S+y*C))
    dx, dy = (target[early] - path[-1]).T
    # Coordinate medians in the CURRENT base frame, including at off-camera ticks.
    px = np.median(dx*C[-1] + dy*S[-1])
    py = np.median(-dx*S[-1] + dy*C[-1])
    return dict(current_mm=1000*np.hypot(x[-1], y[-1]),
                innovation_mm=1000*np.max(innovation[np.flatnonzero(age < 1e-6)[-11:]]),
                transported_mm=1000*np.hypot(px, py))


def hold_at_revoke(previous_applied):
    """One shadow command only. No release, restart, or dynamics implied."""
    prev = np.asarray(previous_applied, dtype=float)
    if prev.shape != (9,) or not np.isfinite(prev).all() or (abs(prev[2:]) > 1).any():
        raise ValueError("The preceding applied target is required")
    return np.r_[0., 0., prev[2:]]


def checks():
    # Constant 1 mm/tick motion, static target at x=.33 m, then an artificial
    # visual bias on the *last* image. A future frame cannot affect this call.
    t = np.arange(331)
    a = np.zeros((len(t), 10))
    a[:, 0] = a[:, 6] = 1
    a[:, 1] = (t % 5)*.02
    a[:, 3] = .33 - .001*t
    a[-1, 3] += .025
    assert abs(scores(a)["current_mm"] - 25) < 1e-8
    assert scores(a)["transported_mm"] < 1e-8
    # Turn 0.002 rad/tick while stationary at 40 mm radius.
    a[:, 3] = .04*np.cos(.002*t)
    a[:, 4] = .04*np.sin(.002*t)
    a[:, 5] = np.sin(.002*t)
    a[:, 6] = np.cos(.002*t)
    assert abs(scores(a)["transported_mm"] - 40) < 1e-8
    for column, value in ((0, 0), (1, .99), (3, np.nan)):
        b = a.copy()
        b[-10, column] = value
        try:
            scores(b)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    old = np.linspace(-.6, .6, 9)
    held = hold_at_revoke(old)
    assert np.array_equal(held[:2], [0., 0.]) and np.array_equal(held[2:], old[2:])


if __name__ == "__main__":
    checks()
    print("MM10 synthetic checks passed")
