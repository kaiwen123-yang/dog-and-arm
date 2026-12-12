"""One CPU, read-only MM10 log audit. From this folder run python -B handoff_probe.py.
Add --cases to also write per-job scores. Never launches a policy or simulator.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

REV = "377938e5b0c9246d6e9b3c1adc3dd39856c56a2d"
R = Path("/root/autodl-tmp/mm10-replan-20261211")
BASE = Path("/root/autodl-tmp/dog-and-arm-mm10-replan")
PROOF = "results/multimodal/mm10_replan_20261211/batches"


def receipts():
    blobs = subprocess.check_output(["git", "ls-tree", "-r", REV, "--", PROOF]).splitlines()
    ids = [line.split()[2] for line in blobs if line.endswith(b"/receipts.jsonl")]
    assert len(ids) == 120
    seen = set()
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as p:
        for oid in ids:
            p.stdin.write(oid + b"\n")
            p.stdin.flush()
            meta = p.stdout.readline().split()
            assert meta[:2] == [oid, b"blob"]
            buf = p.stdout.read(int(meta[2]))
            assert p.stdout.read(1) == b"\n"
            assert hashlib.sha1(b"blob " + meta[2] + b"\0" + buf).hexdigest().encode() == oid
            for line in buf.splitlines():
                item = json.loads(line)
                r = item["receipt"]
                assert item["seq"] == len(seen)+1 and r["token"] not in seen
                seen.add(r["token"])
                if r["verdict"] != "done":
                    continue
                t = item["result"]
                if t["kind"] != "b1" or t["oracle"]:
                    continue
                s = item["spec"]
                pair = r["job"].startswith("reenter-template-")
                if not pair and not r["job"].startswith(("b1-strict-", "b1-template-", "b1-servo-",
                                                        "closed-vis-", "targeted-closed-")):
                    continue
                assert bool(s.get("tighter")) == pair
                assert r["job"] == t["job"] and r["token"] == t["token"] and t["id"] == s["identity"]
                assert hashlib.sha256(json.dumps(r, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == item["digest"]
                assert s["split"] == "engineering" and t["physical_commands"] == 0
                assert t["draw"] == "MM09-engineering-%06d" % t["i"]
                yield t, s.get("estimator"), pair
        p.stdin.close()
        assert p.wait() == 0 and len(seen) == 19931


def length(a):
    return float(1000*np.linalg.norm(a))


def yaw(a):
    return float(np.degrees(np.arctan2(a[0], a[1])))


def job(t, model, pair):
    folder = R / "jobs" / t["job"]
    path = folder / "motion.npz"
    assert path.resolve() == path
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == t["files"]["motion.npz"]
    with np.load(path, allow_pickle=False) as f:
        x = f["trace"].astype(np.float64)
        assert x.shape == (t["paid"], 29) and np.array_equal(x[:, 0], np.arange(len(x)))
        assert np.isfinite(x).all()
        candidates = np.flatnonzero(x[:, 2])
        revokes = np.flatnonzero(np.diff(x[:, 2]) < 0)+1
        assert t["revoked"] == len(revokes)
        row = dict(job=t["job"], group="reenter" if pair else ("refiner" if model else t["group"]),
                   model=model or "E0", i=t["i"], task=t["task"], events=t["events"],
                   failure=t["failure"] or "none", armed=int(bool(len(candidates))),
                   revocations=t["revoked"])
        if not len(candidates):
            return row
        # Candidate selected by the original non-oracle on-board controller.
        # Give the score function only the public prefix. No judge/command/pose.
        k = int(candidates[0])
        row.update(scores(x[:k+1, 3:13].copy()))
        for start in (100, 200):
            row["anchor_%d_mm" % start] = scores(
                x[:k+1, 3:13].copy(), (start, start+100))["transported_mm"]
        wave = f["wave"]
        assert len(wave) == t["steps"]
        station = float(wave[k*10, 2])*1000
        angle = abs(yaw(x[k, 15:17]))
        xyerror = length(x[k, 6:8] - x[k, 13:15])
        da = yaw(x[k, 8:10]) - yaw(x[k, 15:17])
        row.update(tick=k, phase=int(x[k, 1]), station_mm=station, heading_deg=angle,
                   xyerr_mm=xyerror, yawerr_deg=abs((da+180) % 360-180),
                   handleerr_mm=length(x[k, 10:13] - x[k, 17:20]),
                   e1_geometry=int(station < 10 and angle < 1),
                   in_zone=int(station <= 20 and angle <= 2))
        if not len(revokes):
            return row
        j = int(revokes[0])
        assert j > k and not t["full_from_start"]
        u = np.clip(x[k:j+1, 20:29], -1., 1.)
        hold = hold_at_revoke(u[-2].copy())
        assert np.array_equal(hold[:2], [0., 0.]) and np.array_equal(hold[2:], u[-2, 2:])
        prev = abs(np.diff(u[:-1, 2:8], axis=0)).max(initial=0.)
        jump = abs(u[-1, 2:8]-u[-2, 2:8]).max()
        q = f["qpos"]
        assert q.shape[0] == len(x)+1
        p = float(wave[j*10, 2])*1000
        a = abs(yaw(x[j, 15:17]))
        why = ("invalid" if not x[j, 3] else
               ("xy" if length(x[j, 6:8]) > (9 if pair else 14) else "") +
               ("yaw" if abs(yaw(x[j, 8:10])) > 1.5 else ""))
        assert why and j*10 < t["steps"], (t["job"], j, t["steps"], x[j, :13])
        row.update(rev_tick=j, rev_phase=int(x[j, 1]), rev_cause=why,
                   dt_to_rev_ms=20*(j-k), rev_to_fail_ms=2*(t["steps"]-10*j),
                   rev_in_zone=int(p <= 20 and a <= 2), rev_station_mm=p, rev_yaw_deg=a,
                   base_move_mm=length(q[j, :2] - q[k, :2]),
                   oracle_delta_mm=length(x[j, 13:15] - x[k, 13:15]),
                   estimate_delta_mm=length(x[j, 6:8] - x[k, 6:8]),
                   rev_handleerr_mm=length(x[j, 10:13] - x[j, 17:20]),
                   rev_pre_max=float(prev), rev_arm_delta=float(jump),
                   rev_base_cmd=int(bool(np.any(u[-1, :2]))),
                   rearmed=int(bool(np.any(x[j+1:, 2]))))
        return row


def compare(t, s):
    """Find actual 9 vs 14 mm interventions with full observed prefix equality."""
    assert t["draw"] == s["draw"] and t["estimator"] == s["estimator"]
    assert t["group"] == s["group"] == "servo" and t["code"] == s["code"]
    out = dict(i=t["i"], task=t["task"], events9=t["events"], events14=s["events"],
               failure9=t["failure"], failure14=s["failure"])
    with np.load(R/"jobs"/t["job"]/"motion.npz", allow_pickle=False) as a, \
         np.load(R/"jobs"/s["job"]/"motion.npz", allow_pickle=False) as b:
        x, y = a["trace"], b["trace"]
        if np.array_equal(x, y):
            return dict(out, comparison="same_trace")
        n = min(len(x), len(y))
        diff = np.flatnonzero((x[:n] != y[:n]).any(axis=1))
        if not len(diff):
            return dict(out, comparison="length")
        j = int(diff[0])
        out["tick"] = j
        if not (j and x[j-1, 2] and not x[j, 2] and y[j, 2] and
                np.array_equal(x[j, 3:20], y[j, 3:20]) and x[j, 1] == y[j, 1] and
                all(np.array_equal(a[k][:j+1], b[k][:j+1]) for k in ("qpos", "qvel")) and
                np.array_equal(a["wave"][:10*j], b["wave"][:10*j])):
            return dict(out, comparison="other_first_difference")
        assert 9 < length(x[j, 6:8]) <= 14
        jump = lambda z: float(abs(np.diff(np.clip(z[j-1:j+1, 22:28], -1, 1), axis=0)).max())
        return dict(out, comparison="threshold", phase=int(x[j, 1]), estimate_mm=length(x[j, 6:8]),
                    real_mm=float(a["wave"][10*j, 2])*1000, yaw_deg=abs(yaw(x[j, 15:17])),
                    jump9=jump(x), jump14=jump(y), base9=float(x[j, 20]), base14=float(y[j, 20]),
                    remaining9_ms=(t["steps"]-10*j)*2, remaining14_ms=(s["steps"]-10*j)*2)


def records():
    if "--remote" in sys.argv:
        assert Path.cwd() == BASE and os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert os.nice(0) == 19
        checks()
        jobs = list(receipts())
        rows = [job(*item) for item in jobs]
        bank = {t["job"]:t for t, _, _ in jobs}
        pairs = [compare(t, bank["b1-servo-%03d" % t["i"]]) for t, _, pair in jobs if pair]
        print(json.dumps([rows, pairs], separators=(",", ":"), allow_nan=False))
        sys.exit(0)
    path = Path(__file__).resolve()
    guard = path.with_name("handoff_guard.py").read_text(encoding="utf-8")
    source = guard.split('if __name__ == "__main__":')[0] + "\n" + path.read_text(encoding="utf-8")
    command = (f"source {R.as_posix()}/env.sh && export GIT_OPTIONAL_LOCKS=0 CUDA_VISIBLE_DEVICES='' && "
               "nice -n 19 python -BI - --remote")
    pipe = subprocess.run(["ssh", "-o", "BatchMode=yes", "d54", command],
                          input=source.encode(), stdout=subprocess.PIPE, check=True)
    rows, pairs = json.loads(pipe.stdout)
    return sorted(rows, key=lambda r:r["job"]), sorted(pairs, key=lambda r:r["i"])


def q(rows, key, p=.5):
    return round(float(np.quantile([r[key] for r in rows], p)), 6) if rows else None


def summarize(group, rows):
    a = [r for r in rows if r["armed"]]
    rev = [r for r in a if r["revocations"]]
    r2 = [r for r in rev if r["phase"] >= 2]
    return dict(group=group, n=len(rows), draws=len(set(r["i"] for r in rows)),
                armed=len(a), E0=sum(r["phase"] == 0 for r in a), E1=sum(r["phase"] == 1 for r in a),
                E2plus=sum(r["phase"] >= 2 for r in a), in_zone=sum(r["in_zone"] for r in a),
                e1_geometry=sum(r["e1_geometry"] for r in a),
                est_dist_mm=q(a, "current_mm"), station_mm=q(a, "station_mm"),
                xyerr_mm=q(a, "xyerr_mm"), xyerr_p90_mm=q(a, "xyerr_mm", .9),
                yawerr_p90_deg=q(a, "yawerr_deg", .9), handleerr_mm=q(a, "handleerr_mm"),
                handleerr_p90_mm=q(a, "handleerr_mm", .9),
                revoked=len(rev), revoked_E2plus=len(r2), rev_in_zone_E2plus=sum(r["rev_in_zone"] for r in r2),
                rev_jump_E2plus=q(r2, "rev_arm_delta"), E2_end=sum(r["events"] >= 2 for r in rows),
                E3_end=sum(r["events"] >= 3 for r in rows), E4_end=sum(r["events"] >= 4 for r in rows))


def revoke(group, a):
    def count(k, val):
        return sum(r[k] == val for r in a)
    return dict(group=group, n=len(a), draws=len(set(r["i"] for r in a)),
                models=len(set(r["model"] for r in a)), in_zone=count("rev_in_zone", 1),
                phase2=count("rev_phase", 2), phase3=count("rev_phase", 3),
                xy=count("rev_cause", "xy"), yaw=count("rev_cause", "yaw"),
                both=count("rev_cause", "xyyaw"), invalid=count("rev_cause", "invalid"),
                t_to_revoke_ms=q(a, "dt_to_rev_ms"), base_move_mm=q(a, "base_move_mm"),
                max_base_move_mm=q(a, "base_move_mm", 1), oracle_delta_mm=q(a, "oracle_delta_mm"),
                estimate_delta_mm=q(a, "estimate_delta_mm"), handleerr_mm=q(a, "handleerr_mm"),
                rev_handleerr_mm=q(a, "rev_handleerr_mm"), prior_jump_max=q(a, "rev_pre_max", 1),
                jump_median=q(a, "rev_arm_delta"), jump_min=q(a, "rev_arm_delta", 0),
                jump_over_0p5=sum(r["rev_arm_delta"] > .5 for r in a),
                nonzero_base=count("rev_base_cmd", 1), rearmed=count("rearmed", 1),
                t_to_fail_ms=q(a, "rev_to_fail_ms"), failed_le100ms=sum(r["rev_to_fail_ms"] <= 100 for r in a),
                failed_le500ms=sum(r["rev_to_fail_ms"] <= 500 for r in a),
                failures=json.dumps(dict(Counter(r["failure"] for r in a)), sort_keys=True))


def evaluate(group, rows):
    # Calibration uses the same 16 parent IDs across all estimator versions.
    a = [r for r in rows if r["armed"]]
    cal = [r for r in a if r["i"] < 16]
    lo = 16 if group == "refiner" else 32
    b = [r for r in a if r["i"] >= lo]
    methods = [("all", None, None)]
    for key in ("current_mm", "innovation_mm", "transported_mm"):
        if key == "innovation_mm" and group == "template":
            continue
        methods.append(("cal_median", key, float(np.median([r[key] for r in cal]))))
    for key in ("transported_mm", "anchor_100_mm", "anchor_200_mm"):
        for th in (5., 10., 20.):
            methods.append(("fixed", key, th))
    for mode, metric, th in methods:
        take = [r for r in b if th is None or r[metric] <= th]
        yield dict(group=group, calibration=len(cal), min_i=lo, jobs=sum(r["i"] >= lo for r in rows),
                   candidates=len(b), rule=mode, score=metric, threshold_mm=th, allow=len(take),
                   distinct_allowed=len(set(r["i"] for r in take)),
                   in_zone=sum(r["in_zone"] for r in take),
                   outside=sum(1-r["in_zone"] for r in take),
                   e1_geometry=sum(r["e1_geometry"] for r in take),
                   E2plus=sum(r["phase"] >= 2 for r in take),
                   early=sum(r["phase"] < 2 for r in take),
                   E2plus_rejected=sum(r["phase"] >= 2 for r in b)-sum(r["phase"] >= 2 for r in take),
                   station_med_mm=q(take, "station_mm"), station_p90_mm=q(take, "station_mm", .9),
                   handleerr_p90_mm=q(take, "handleerr_mm", .9),
                   later_revoked_in_log=sum(bool(r["revocations"]) for r in take))


def budget(group, rows):
    """Compare logged errors with the inradius of two proposed offset stations.
    No physical relocation, command change, or counterfactual success is inferred.
    """
    for side, shift in (("pull", 10.), ("push", float(np.hypot(5, 10)))):
        lo = 16 if group == "refiner" else 32
        a = [r for r in rows if r["i"] >= lo and r["armed"] and r["task"].startswith(side)]
        margin = 20.-shift
        for cap in (None, 10., 20.):
            b = [r for r in a if cap is None or r["transported_mm"] <= cap]
            yield dict(group=group, side=side, min_i=lo, remaining_mm=margin,
                       anchor_cut_mm=cap, candidates=len(a), allow=len(b),
                       distinct=len(set(r["i"] for r in b)), xy_error_med_mm=q(b,"xyerr_mm"),
                       xy_error_p90_mm=q(b,"xyerr_mm",.9), yaw_error_p90_deg=q(b,"yawerr_deg",.9),
                       residual_within=sum(r["xyerr_mm"] <= margin for r in b),
                       residual_and_yaw_within=sum(r["xyerr_mm"] <= margin and r["yawerr_deg"] <= 2
                                                   for r in b))


def write(name, rows):
    path = Path(__file__).resolve().with_name("handoff_" + name + ".csv")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        out.writeheader()
        out.writerows(rows)
    print(path.name, len(rows))


def main():
    rows, pairs = records()
    assert len(rows) == len(set(r["job"] for r in rows)) == 896
    assert [r["i"] for r in pairs] == list(range(32))
    groups = {g: [r for r in rows if r["group"] == g] for g in ("strict", "template", "servo", "refiner")}
    models = sorted(set(r["model"] for r in groups["refiner"]))
    assert len(models) == 15
    panels = {m: [r for r in groups["refiner"] if r["model"] == m] for m in models}
    for name, subset in {**groups, **panels}.items():
        if name == "refiner":
            continue
        assert sorted(r["i"] for r in subset) == list(range(32 if name in panels else 128))
    extra = dict(servo32=[r for r in groups["servo"] if r["i"] < 32],
                 reenter=[r for r in rows if r["group"] == "reenter"])
    stats = [summarize(name, subset) for name, subset in {**groups, **extra, **panels}.items()]
    gates = [entry for name, subset in groups.items() for entry in evaluate(name, subset)]
    revs = []
    for name, subset in groups.items():
        a = [r for r in subset if r["revocations"]]
        if a:
            revs.append(revoke(name, a))
        for phase in (0, 1, 2):
            selected = [r for r in a if r["phase"] == phase]
            if selected:
                revs.append(revoke(name+"_E"+str(phase), selected))
    write("groups", stats)
    write("thresholds", gates)
    write("margin", [v for name, subset in groups.items() for v in budget(name, subset)])
    write("revocation", revs)
    write("paired", pairs)
    if "--cases" in sys.argv:
        write("cases", rows)


if __name__ == "__main__":
    main()
