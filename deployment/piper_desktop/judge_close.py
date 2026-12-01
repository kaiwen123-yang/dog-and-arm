"""Judge a fresh grasp and passive door closure from the registered open, stowed state."""
from pathlib import Path

from .judge_open import _score, main


RULES = Path(__file__).resolve().parents[2] / "config/piper_desktop_close_judge.json"


def score(trace, *, target_deg=None, phase_rate=1.):
    return _score(trace, RULES, target_deg=target_deg, phase_rate=phase_rate)


if __name__ == "__main__":
    main(score, __doc__)
