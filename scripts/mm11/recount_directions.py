"""Audit the historical MM05 action-effect test. Stdlib only, no model execution."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / "results/multimodal/mm05_20261202/E.json"
MODES = ["first_contact","support_loss","bilateral_loaded","release_retreat","no_contact"]


def tally(rows):
    def count(pred):
        return sum(bool(pred(r)) for r in rows)
    return dict(n=len(rows),
                model_plus_over_minus=count(lambda r:r["predicted"][2]>r["predicted"][0]),
                sign_agreement=count(lambda r:r["agreement"]),
                native_plus_over_zero=count(lambda r:r["native"][2]>r["native"][1]+1e-8),
                native_minus_over_zero=count(lambda r:r["native"][0]>r["native"][1]+1e-8),
                any_over_zero=count(lambda r:max(r["native"][0::2])>r["native"][1]+1e-8),
                all_full_windows=count(lambda r:min(r["native_substeps"])==80),
                sign_agreement_in_full_windows=count(lambda r:r["agreement"] and min(r["native_substeps"])==80))


def audit(data):
    groups = defaultdict(list)
    formal = {k:dict(n=0,success=0,settled=0) for k in ("no-WM","H8")}
    if set(data["seeds"]) != {"1701","1702","1703"}:
        raise ValueError("expected the three MM05 seeds")
    for seed, item in sorted(data["seeds"].items()):
        cases = item["direction"]["cases"]
        if len(cases)!=32:
            raise ValueError("case count")
        for r in cases:
            p, y = r["predicted"], r["native"]
            if (r["mode"] not in MODES or len(p)!=3 or len(y)!=3 or
                len(r["native_substeps"])!=3 or not all(map(math.isfinite,p+y))):
                raise ValueError("malformed triplet")
            dp, dy = p[2]-p[0], y[2]-y[0]
            if r["agreement"] != (abs(dp)>1e-8 and abs(dy)>1e-8 and (dp>0)==(dy>0)):
                raise ValueError("disagrees with source definition")
            for g in ["all",seed,r["mode"]]:
                groups[g].append(r)
            if r["mode"] in MODES[:3]:
                groups["critical"].append(r)
        for k,row in formal.items():
            v = item["pair"][k]
            row["n"] += v["denominator"]
            for field in ("success","settled"):
                row[field] += v[field]
    return dict(source=str(DEFAULT.name), note="MM05 only. H8 reward comparisons are not complete task successes. Branches are ordered minus, zero, plus.",
                original_admission=data["admitted"], paired_rollouts=formal,
                directions={k:tally(rows) for k,rows in groups.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=DEFAULT)
    print(json.dumps(audit(json.loads(parser.parse_args().source.read_text())),indent=2,sort_keys=True))
