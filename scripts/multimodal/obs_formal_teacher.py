"""Frozen 100 continuous + 20 legacy P6 teacher regressions on the same nine-dimensional executor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from scripts.multimodal.obs_budget import guard,digest,put,read,REG,REPO,result_root
from scripts.multimodal.obs_eval import summarize
from scripts.multimodal.obs_native import draw,legacy_draw,PUBLIC,TASKS
from scripts.multimodal.obs_teacher import run_case

NAME="P6-privileged-high/analytic-local-low"

def run_one(args):
    root,folder,job=args
    r=run_case(root,job,folder,"frozen")
    if r["origin"]!="frame0" or r["teacher_steps"]!=r["paid_decisions"]:
        raise RuntimeError("Frozen engineering reference lost teacher identity")
    return str(folder/"result.json")


def run(root,workers):
    root=result_root(root);scope=root/"F/formal/engineering"
    with guard(scope/"suite.lock"):
        if (scope/"summary.json").exists():return read(scope/"summary.json")
        frozen=read(root/"F/frozen.json")
        if not frozen or not frozen["packages"] or frozen["protocol"]!=digest(REG):
            raise RuntimeError("Full protocol/candidate freeze required before loading test draws")
        for name,sha in frozen["sources"].items():
            if digest(REPO/"scripts/multimodal"/name)!=sha:raise RuntimeError(f"Frozen code changed: {name}")
        if frozen["look"]!=read(root/"A/selection.json")["selected"]:raise ValueError("Frozen teacher view changed")
        budget=read(REG)["budgets"]["frozen_evaluation"]["engineering_new_and_legacy_attempts_cap"]
        # Enumeration occurs only after comparing the code, protocol and selected view with the freeze.
        suites={"new-test":[draw("test",i) for i in range(100)],
                "legacy-public":[legacy_draw(scene,side,goal) for scene in PUBLIC for side,goal in TASKS]}
        jobs=[];spec=[]
        for split,jj in suites.items():
            for i,j in enumerate(jj):
                ident=f"formal-engineering-{split}-{i:03d}"
                job=j|dict(id=ident,method=NAME,role="engineering-formal",look=frozen["look"])
                jobs.append((root,scope/split/f"{i:04d}",job));spec.append(job)
        if len(jobs)!=budget or len({j["id"] for j in spec})!=budget:
            raise ValueError("Engineering frozen subcap mismatch")
        prior=read(scope/"spec.json")
        current=dict(frozen_sha=digest(root/"F/frozen.json"),attempts_cap=budget,jobs=spec,
                method="privileged P6 reference, true geometry/teacher phase; same actual analytic low")
        if prior and prior!=current:raise ValueError("Frozen engineering identities changed")
        if not prior:put(scope/"spec.json",current)
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as ex:
            paths=list(ex.map(run_one,jobs))
        if len(paths)!=budget:raise ValueError("Incomplete reference suite")
        results=dict(new_test=summarize(paths[:100]),legacy_public=summarize(paths[100:]),paths=paths,
                method=NAME,attempts=len(paths),category="frozen",learned_method=False,V_P6_unprivileged=False,
                charged_physics_substeps=sum(read(p)["paid_substeps"] for p in paths))
        put(scope/"summary.json",results);return results

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4,choices=range(1,19));a=p.parse_args()
    run(a.root,a.workers)
