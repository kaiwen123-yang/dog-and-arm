"""Offline evidence review. Only reads local JSON, JSONL and CSV. Does not load models.

Run with Python 3. Optional --manifest is a local JSONL projection with one row per
completed trajectory, including split, root, trace and optional parent_sha256,
initial_state_sha256, prefix_sha256, legacy_root. Use raw digests, not run IDs.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, hashlib, io, json, re, sys

BASE = Path(__file__).resolve().parents[2]
OLD = BASE / "iros_20261212" / "IROS-腿臂协同开门" / "训练协同"
REF = BASE / "iros_20261212" / "review"
SHA = re.compile(r"[a-f0-9]{64}")

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def values(rows, key):
    return {r[key] for r in rows}

def summarize(rows):
    hashes = values(rows, "trace")
    require(all(SHA.fullmatch(h) for h in hashes), "invalid trace id")
    return dict(rows=len(rows), roots=len(values(rows,"root")), traces=len(hashes),
                repeated_rows=len(rows)-len(hashes))

def known_roots(x):
    if isinstance(x,dict):
        if isinstance(x.get("root"),str) and SHA.fullmatch(x["root"]):
            yield x["root"]
        for v in x.values():
            yield from known_roots(v)
    elif isinstance(x,list):
        for y in x:
            yield from known_roots(y)

def historical():
    d1 = read(OLD / "首批核验.json")
    d2 = read(OLD / "续研" / "D002核验.json")
    d3 = read(OLD / "D003" / "D-summary.json")
    r2 = [r for p in d2["panels"].values() for r in p["rows"]]
    r3 = list(d3["details"].values())
    rows = read(REF / "nine_frame_audit.json")["rows"]
    phase = read(REF / "phase.json")["rows"]
    by_root = Counter(r["root"] for r in rows)
    a,b = values(rows,"trace"), values(phase,"trace")
    require(a==b and len(a)==len(rows)==len(phase), "history/phase cohort changed")
    require(a <= values(r2+r3,"trace"), "nine-frame source absent in D002/D003")
    require(not values(r2,"root") & values(r3,"root"), "D002/D003 root overlap")
    oldroots = set(known_roots(d1)) | values(r2+r3,"root")
    oldtraces = values(r2+r3,"trace")
    counts = lambda field:{k:sum(x["n"] for x in rows if x[field]==k)
                           for k in sorted(values(rows,field))}
    hist = dict(D001=dict(reserved=d1["reserved_roots"], executed_roots=d1["unique_native_roots"],
        extracted_root_ids=len(set(known_roots(d1))), visual_train=d1["train"]),
        D002=summarize(r2), D003_D=summarize(r3),
        D002_shared_panels=d2["splits"]["blocks"],
        nine_frame=dict(**summarize(rows), phase_common_traces=len(a&b),
            traces_per_root=dict(Counter(by_root.values())),
            all_windows=sum(x["all9"] for x in rows), loaded=sum(x["n"] for x in rows),
            nonzero_previous_base=sum(x["nonzero_high_base"] for x in rows),
            windows_by_load=counts("load"),windows_by_task=counts("task"),
            windows_by_panel=counts("panel"),min_windows=min(x["n"] for x in rows),
            max_windows=max(x["n"] for x in rows),
            moving_false_05=sum(x["free"]["moving"]["over05"] for x in rows if "free" in x),
            moving_free=sum(x["free"]["moving"]["n"] for x in rows if "free" in x)))
    return hist,oldroots,oldtraces

def design():
    decision = read(BASE / "IROS-D004" / "decision.json")
    raw = (REF/"domain_design.csv").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    require(sha==decision["domain"]["csv_sha256"], "design hash mismatch")
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    require(Counter(x["split"] for x in rows)==decision["domain"]["counts"],"split counts")
    require(len({(x["root"],x["shift"],x["arm_profile"],x["load"]) for x in rows})==len(rows),"duplicate design key")
    split={}
    for s in sorted(values(rows,"split")):
        w=[r for r in rows if r["split"]==s]
        split[s]=dict(rows=len(w),roots=len(values(w,"root")),
                      task_base_pairs=len({(r["task"],r["base_profile"]) for r in w}),
                      arm_types=len(values(w,"arm_profile")))
    precision={}
    for f in ("environment_seed","noise_seed"):
        seedset=values(rows,f)
        precision[f]=sum(int(float(z))!=int(z) for z in seedset)
        require(len(seedset)==len(values(rows,"root")), "seed uniqueness")
    base=defaultdict(set)
    for r in rows:
        base[r["root"]].add(r["base_profile"])
    return dict(sha256=sha, design_only=True,split=split,roots_with_multiple_base_profiles=sum(len(x)>1 for x in base.values()),
                seed_values_changed_by_float64=precision)

def check_manifest(rows, oldroots, oldtraces):
    groups=defaultdict(set)
    repeats=Counter()
    errors=[]
    optional=Counter()
    require(bool(rows),"empty manifest")
    for i,r in enumerate(rows,1):
        r=dict(r)
        if "trace" in r:
            require(r.get("trace_sha256",r["trace"])==r["trace"],"trace id mismatch")
            r["trace_sha256"]=r["trace"]
        if "root" in r:
            require(r.get("legacy_root",r["root"])==r["root"],"legacy root mismatch")
            r["legacy_root"]=r["root"]
        require("legacy_root" in r or "parent_sha256" in r, f"row {i} missing root")
        s=r["split"]
        require(s in ("train","calibration","dev","shift_dev","diagnostic"),f"row {i} invalid split")
        for field in ("parent_sha256","trace_sha256","initial_state_sha256","prefix_sha256","legacy_root"):
            if field not in r and field!="trace_sha256":
                continue
            x=r[field]
            require(isinstance(x,str) and SHA.fullmatch(x),f"row {i} invalid {field}")
            optional[field]+=1
            groups[field,x].add(s)
            if s!="diagnostic" and (x in oldroots or x in oldtraces):
                errors.append({"row":i,"field":field,"reason":"known historical content"})
        repeats[s,r["trace_sha256"]]+=1
    for (k,x),sets in groups.items():
        if len(sets)>1:
            errors.append(dict(field=k,digest=x,splits=sorted(sets),reason="cross-split"))
    return dict(n=len(rows),split_counts=dict(Counter(r["split"] for r in rows)),checked_fields=optional,conflicts=errors,
        repeated_within_split=sum(v-1 for v in repeats.values()),
        limitation="Indexed historical IDs and provided hashes only. No raw trajectory or full historical registry audit.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=Path)
    opt=ap.parse_args()
    hist,roots,traces=historical()
    answer={"historical_metadata":hist,"design":design()}
    if opt.manifest:
        rows=[json.loads(line) for line in opt.manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        answer["manifest"]=check_manifest(rows,roots,traces)
    print(json.dumps(answer,indent=2,sort_keys=True))
    sys.exit(2 if answer.get("manifest",{}).get("conflicts") else 0)
