"""Off-policy descriptive contrasts. Never use these full-trajectory returns as on-policy labels."""
from pathlib import Path
from statistics import median
import json
from itertools import product
from scenarios import LAWS,PROFILES,design


def changes(t):
    # Ordering in the 2x2 block is nominal, add arm, add posture, add both.
    return t[3]-t[1]-t[2]+t[0]


def analyze(rows):
    env=design()
    grid={(v["env"],v["profile"],v["law"]):v for v in rows}
    assert len(rows)==len(grid)==128
    by_group={}
    effects=[]
    for i,p in product(range(8),PROFILES):
        r=[grid[i,p,l] for l in LAWS]
        assert len({v["initial"] for v in r})==1
        mode=[int(v["pass_p6"]) for v in r]
        row=dict(root=i,profile=p,order=list(LAWS),pass_pattern="".join(str(x)for x in mode),
                 joint_only=bool(mode[3] and not any(mode[:3])),
                 loss_vs_arm=bool(mode[1] and not mode[3]),gain_vs_arm=bool(not mode[1] and mode[3]),
                 binary_interaction=changes(mode),split=env[i]["split"])
        # Full trajectories can end at unequal times. Use matched event windows only.
        if p!="quiet" and all(v["post300"] and v["post300"][3]==150 for v in r):
            row["post300_diagnostic"]={label:changes([v["post300"][k] for v in r])
                 for k,label in enumerate(["net_peak_N","tcp_peak_mm","speed_peak_rad_s"])}
        effects.append(row)
    for split in ("inner","shift","pooled"):
        sel=[e for e in effects if split=="pooled" or e["split"]==split]
        pairs={};group=[i for i in range(8) if split=="pooled" or env[i]["split"]==split]
        for law in LAWS:
            common=[];no_common=[]
            for i in group:
                smooth=grid[i,"resist",law]
                abrupt=grid[i,"release",law]
                key=str(abrupt["off_tick"])
                if key not in smooth["marks"]:
                    assert smooth["digest"]==abrupt["digest"]
                    no_common.append(i)
                    continue
                assert smooth["marks"][key]==abrupt["marks"][key]
                if min(abrupt["post300"][3],smooth["post300"][3])<150:
                    no_common.append(i)
                    continue
                common.append((i,smooth["post300"],abrupt["post300"]))
            pairs[law]=dict(complete_post300=len(common),excluded_roots=no_common)
            if common:
                for k,label in enumerate(("net_peak_N","tcp_peak_mm","speed_peak_rad_s")):
                    pairs[law][label]=dict(median_smooth=median(a[k]for _,a,b in common),
                        median_abrupt=median(b[k]for _,a,b in common),
                        median_paired_delta=median(b[k]-a[k]for _,a,b in common))
        by_group[split]=dict(roots=len(group),conditions=len(sel),gain_vs_arm=sum(e["gain_vs_arm"]for e in sel),
                    loss_vs_arm=sum(e["loss_vs_arm"]for e in sel),joint_only=sum(e["joint_only"]for e in sel),
                    matched_drop=pairs)
    return dict(groups=by_group,rows=effects,note="Same initial draw, closed-loop paths. NOT snapshot forks or PPO samples.")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(json.loads(Path(__file__).with_name("trials.json").read_bytes())),
                     indent=2,allow_nan=False))

