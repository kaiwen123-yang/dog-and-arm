"""Post-hoc geometric baseline. No actuator, sensor or SSH access.

Requires stance_grid.csv from stance_scan.py. Output is a development
shortlist, never an execution authorization.
"""
import csv
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFSET = tuple(product((-5, 0, 5), (-5, 0, 5), (-1, 0, 1)))
ORIGIN = (0, 0, 0)


def shortlist(rows):
    grid = {}
    for row in rows:
        if row["in_zone"] != "1":
            continue
        key = tuple(float(row[field]) for field in ("x_mm", "y_mm", "yaw_deg"))
        if key in grid:
            raise ValueError(f"duplicate pose {key}")
        grid[key] = row

    scored = {}
    for pt in grid:
        cells = [grid.get(tuple(a + b for a, b in zip(pt, shift))) for shift in OFFSET]
        if any(cell is None or cell["complete"] != "1" for cell in cells):
            continue
        scored[pt] = (max(float(c["gain_deg_mm"]) for c in cells),
                      min(float(c["base_gap_mm"]) for c in cells),
                      min(float(c["margin_deg"]) for c in cells))
    if ORIGIN not in scored:
        return None  # no reference certificate in this finite grid
    ref = scored[ORIGIN]
    eligible = {k: v for k, v in scored.items() if v[1] >= ref[1] and v[2] >= ref[2]}
    point = min(eligible, key=lambda k: (eligible[k][0], k[0]**2 + k[1]**2, abs(k[2]), k))
    out = dict(fully_sampled_and_passed=len(scored), preserving_margins=len(eligible))
    for label, p in (("fixed", ORIGIN), ("selected", point)):
        g, gap, margin = scored[p]
        out.update({f"{label}_{k}": val for k, val in zip(
            ("x_mm","y_mm","yaw_deg","max_deg_mm","min_gap_mm","min_margin_deg"), (*p,g,gap,margin))})
    return out


def main():
    with (ROOT / "stance_grid.csv").open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    result = []
    for side, goal in product(("pull","push"), ("15","25")):
        rows = [r for r in data if r["side"] == side and r["goal_deg"] == goal]
        chosen = shortlist(rows)
        assert chosen is not None and chosen == shortlist(reversed(rows))
        assert shortlist([dict(r,complete="0") for r in rows]) is None
        assert chosen["selected_max_deg_mm"] <= chosen["fixed_max_deg_mm"]
        result.append(dict(side=side, goal_deg=goal, **chosen))
    with (ROOT / "stance_selection.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
