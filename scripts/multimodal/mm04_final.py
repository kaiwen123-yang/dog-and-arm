"""Freeze all registered candidates before a single joint formal evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import itertools
import json
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

from scripts.multimodal.mm03_b import TASKS, emit, freeze_file
from scripts.multimodal.mm04_evidence import FixedPolicy, LEGACY, REG, hash_file, video

SEEDS = (1701, 1702, 1703)
PUBLIC = ("tr_nominal", "va_pose", "te_combination", "te_mm02_combo_a", "te_mm02_combo_b")


def load(path):
    return json.loads(Path(path).read_bytes())


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def verify(path, digest):
    if hash_file(path) != digest:
        raise ValueError(f"Frozen file changed: {path}")


def freeze_candidates(root):
    selection_path = root / "F/final-selection.json"
    selection = load(selection_path)
    if selection["closed"] is not True or type(selection["wm_included"]) is not bool:
        raise ValueError("Selection has not closed")
    if not selection["closure_receipts"] or not all(Path(p).is_file() for p in selection["closure_receipts"]):
        raise ValueError("Missing training/selection closure evidence")
    if not selection["wm_included"] and not selection.get("wm_reason"):
        raise ValueError("WM omission needs an explicit reason")
    required = {"M-BC", "M-RL"} | ({"M-RL-WM"} if selection["wm_included"] else set())
    candidates = selection["new_candidates"]
    identities = [(r["method"], r["seed"]) for r in candidates]
    if sorted(identities) != sorted(itertools.product(required, SEEDS)):
        raise ValueError("Incomplete or duplicate new candidate matrix")
    registered = {(r["method"], r["seed"]): r for r in load(REG)["legacy_candidates_to_lock"]}
    legacy = [r for r in load(root / "A/legacy-lock.json") if r["identity"] == "best"]
    if len(legacy) != 9 or len(registered) != 9 or set(registered) != {(r["method"], r["seed"]) for r in legacy}:
        raise ValueError("Incomplete legacy candidate lock")
    packages = []
    for row in legacy:
        record = registered[row["method"], row["seed"]]
        for key in ("full", "deploy"):
            if (row[key], row[key + "_sha256"]) != (record[key], record[key + "_sha256"]):
                raise ValueError("Legacy candidate differs from registration")
            verify(row[key], row[key + "_sha256"])
        packages.append(dict(method=row["method"], seed=row["seed"], round=record["round"],
            implementation="legacy", checkpoint=row["deploy"], sha256=row["deploy_sha256"]))
    for row in candidates:
        verify(row["checkpoint"], row["sha256"])
        packages.append(dict(method=row["method"], seed=row["seed"], implementation="residual",
            checkpoint=row["checkpoint"], sha256=row["sha256"]))
    record = dict(selection_sha256=hash_file(selection_path), packages=packages,
        maximum_registered=648, planned=36 * len(packages), public_per_package=20, held_per_package=16,
        omitted=[] if selection["wm_included"] else [dict(method="M-RL-WM", outcome="NA", reason=selection["wm_reason"])])
    freeze_file(root / "F/formal-run/B/candidate_freeze.json", record)
    return record


class Policy:
    def __init__(self, root, candidate):
        self.root, self.c = root, candidate
        self.lane = None
        verify(candidate["checkpoint"], candidate["sha256"])
        if candidate["implementation"] == "residual":
            import numpy as np
            import torch
            from scripts.multimodal.mm04_de import Frozen, Lane, Learner
            package = torch.load(candidate["checkpoint"], map_location="cpu", weights_only=False)
            ident = package["identity"]
            if ident["seed"] != candidate["seed"]:
                raise ValueError("Seed differs from checkpoint identity")
            verify(ident["parent"], ident["parent_sha256"])
            if ident["low"]:
                verify(ident["low"], ident["low_sha256"])
            self.args = SimpleNamespace(root=root, legacy=LEGACY, variant=candidate["method"])
            base = Frozen(ident["parent"], ident["low"], "cuda")
            model = Learner(base.dim, "cuda")
            model.load(package["learning"])
            model.actor.eval()
            self.lane = Lane(self.args, base, model, np.random.default_rng(candidate["seed"]))

    def close(self):
        if self.lane:
            self.lane.close()

    def evaluate(self, run, partition, scene, side, goal):
        c = self.c
        case_id = f"{c['method']}-{c['seed']}-{scene}-{side}{goal}"
        case = run / "B" / partition / case_id
        case.mkdir(parents=True, exist_ok=True)
        with locked(case / "evaluation.lock"):
            freeze_file(case / "identity.json", dict(candidate=c, partition=partition, scene=scene, side=side, goal=goal))
            if c["implementation"] == "belief":
                from scripts.multimodal.mm04_c_eval import confirm_candidate
                result = confirm_candidate(self.root,c,case,scene,side,goal)
            elif self.lane:
                from scripts.multimodal.mm04_de import job, checked_case
                request = job(self.args, case, (scene, side, goal), 10**9, evaluation=True)
                result, _ = checked_case(self.lane, request)
            else:
                from scripts.multimodal.mm03_b_physics import episode
                request = dict(id=case_id, mode="pure", use="evaluation", method=c["method"], seed=c["seed"],
                    round=c["round"], checkpoint=c["checkpoint"], partition=partition, scene=scene, side=side, goal=goal)
                marker = case / "dispatched.json"
                if not (case/"result.json").exists() and not (case/"episode/metadata.json").exists():
                    if marker.exists():
                        raise RuntimeError(f"Reconcile interrupted physical reservation: {case}")
                    emit(marker, request)
                result = episode((str(run), request), policy_factory=lambda path, **kw: FixedPolicy(path, c.get("fixed_width",1), True))
            ensure_pure(result)
            if result["success"] and run != self.root/"F/confirmation-run":
                event_id = hash_file(case/"identity.json")[:16]
                emit(self.root/"success"/(case_id+"-"+event_id+".json"), dict(case=str(case/"result.json"),
                    checkpoint=c["checkpoint"], checkpoint_sha256=c["sha256"], episode=str(case/"episode"),
                    candidate=c, executor="pure_frame0"))
        return dict(method=c["method"], seed=c["seed"], scene=scene, side=side, goal=goal,
            success=bool(result["success"]), events=result["events"], teacher_steps=0,
            physics_steps=result["physics_steps"], result=str(case/"result.json"))


def ensure_pure(result):
    if (result.get("teacher_steps") != 0 or result.get("teacher_substeps", 0)
        or result.get("budget_truncate") or result.get("mode", "pure") != "pure"
        or result.get("origin", "frame0") != "frame0"):
        raise ValueError("An incomplete or teacher-assisted case reached the pure evaluation")


def evaluate_package(payload):
    root, package, scenes = payload
    policy = Policy(root, package)
    try:
        return [policy.evaluate(root/"F/formal-run", "formal", scene, side, goal)
                for scene, (side, goal) in itertools.product(scenes, TASKS)]
    finally:
        policy.close()


def formal(root, workers):
    with locked(root/"F/formal.lock"):
        frozen = freeze_candidates(root)
        old_registration = REG.parent.parent/"multimodal_mm03_20261126/registration.json"
        held = [r["id"] for r in load(old_registration)["splits"]["new_blind_scenes"]]
        if len(held) != 4 or len(set(held) | set(PUBLIC)) != 9 or len(TASKS) != 4:
            raise ValueError("Formal scenario count changed")
        freeze_file(root/"F/blind-open.json",dict(candidate_sha256=hash_file(root/"F/formal-run/B/candidate_freeze.json"),
            split_sha256=hash_file(old_registration), held=held, public=list(PUBLIC)))
        # Independent four-case shards all use the original width-one policy. A long
        # retreat in one condition cannot leave the other native lanes idle.
        payloads = [(root, p, [scene]) for scene in [*PUBLIC,*held] for p in frozen["packages"]]
        if workers == 1:
            rows = list(itertools.chain.from_iterable(map(evaluate_package, payloads)))
        else:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                rows = list(itertools.chain.from_iterable(pool.map(evaluate_package,payloads,chunksize=1)))
        by_package={(p["method"],p["seed"]):i for i,p in enumerate(frozen["packages"])}
        by_scene={scene:i for i,scene in enumerate([*PUBLIC,*held])}
        rows.sort(key=lambda x:(by_package[x["method"],x["seed"]],by_scene[x["scene"]],TASKS.index((x["side"],x["goal"]))))
        if len(rows) != frozen["planned"]:
            raise ValueError("Formal case ledger incomplete")
        emit(root/"F/formal.json",dict(state="completed", cases=rows, omitted=frozen["omitted"],
            success=sum(r["success"] for r in rows), denominator=len(rows), teacher_steps=0,
            physics_steps=sum(r["physics_steps"] for r in rows), training_updates=0))


def find_success(root):
    events = sorted([*(root/"success").glob("*.json"), *(root/"A/B/success").glob("*.json")],
        key=lambda p:(p.stat().st_mtime_ns,str(p)))
    for p in events:
        event = load(p)
        case = Path(event["case"]).parent
        result = load(case/"result.json")
        if not result["success"] or event.get("executor", event.get("classification")) != "pure_frame0":
            continue
        ensure_pure(result)
        reservation = load(case/"reservation.json") if (case/"reservation.json").exists() else {}
        if reservation.get("exploratory") or not (case/"episode/metadata.json").exists():
            continue
        if "candidate" in event:
            candidate = event["candidate"]
        elif not reservation:
            candidate = dict(implementation="legacy", checkpoint=event["checkpoint"], method=result["method"],
                seed=result["seed"], round=result["round"], sha256=hash_file(event["checkpoint"]))
            diagnostic=root/"A/diagnostics"/(case.name+".json")
            if diagnostic.is_file():
                candidate["fixed_width"]=load(diagnostic)["fixed_width"]
        else:
            import torch
            ck = event["checkpoint"]
            package = torch.load(ck, map_location="cpu", weights_only=False)
            candidate = dict(implementation="residual", checkpoint=ck, sha256=hash_file(ck),
                method=reservation["method"], seed=package["identity"]["seed"])
        return dict(event=str(p), case=str(case), checkpoint=candidate, scene=result["scene"],
                    side=result["side"], goal=result["goal"], source_physics_steps=result["physics_steps"])
    raise FileNotFoundError("No qualifying pure success is available")


def first_success(root):
    with locked(root/"F/first-success.lock"):
        lock_path = root/"F/first-success-source.json"
        if lock_path.exists():
            event = load(lock_path)
        else:
            event = find_success(root)
            freeze_file(lock_path, event)
        if (root/"F/first-success.json").exists():
            return
        from scripts.multimodal.mm04_budget import reserve_confirmation
        if not reserve_confirmation(root,"first-success",5,first_success=True):
            raise RuntimeError("First-success confirmation reservation unavailable")
        run=root/"F/confirmation-run"
        case=Path(event["case"])
        clip=root/"F/videos/first-success.mp4"
        if not clip.with_suffix(".json").exists():
            result=load(case/"result.json")
            if result.get("mode")=="pure":
                video(case,clip,title="First pure student success")
            else:
                from scripts.multimodal.mm03_videos import render
                clip.parent.mkdir(parents=True,exist_ok=True)
                render(case/"result.json",case/"episode",clip,"First pure student success",False)
        if event["scene"] not in PUBLIC and event["scene"].startswith("te_mm03"):
            # A held condition can be confirmed only after joint opening.
            freeze_file(run/"B/candidate_freeze.json", load(root/"F/formal-run/B/candidate_freeze.json"))
        conditions=[("reload",event["scene"],event["side"],event["goal"])]
        conditions.extend(("four","tr_nominal",side,goal) for side,goal in TASKS)
        confirmations=[]
        for partition,scene,side,goal in conditions:
            policy=Policy(root,event["checkpoint"])
            try:
                confirmations.append(policy.evaluate(run, partition, scene, side, goal))
            finally:
                policy.close()
        emit(root/"F/first-success.json",dict(state="completed",source=event,video=str(clip),
            confirmations=confirmations,confirmation_episodes=len(confirmations),
            physics_steps=sum(r["physics_steps"] for r in confirmations),training_updates=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("formal","first-success"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=range(1,17),default=1)
    args=p.parse_args()
    if args.stage=="formal":
        formal(args.root,args.workers)
    else:
        first_success(args.root)


if __name__=="__main__":
    main()
