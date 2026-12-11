"""Offline validation only. No process control, storage changes or GPU work."""
import json
from pathlib import Path
from graphlib import TopologicalSorter

ROOT=Path(__file__).resolve().parents[2]

def validate(g,w):
    def expect(v,reason):
        if not v: raise ValueError(reason)
    expect(g["protocol"]==w["protocol"]=="smv-mm11-s1-r2","wrong protocol")
    lanes=g["lanes"]
    expect(set(lanes)=={f"L{i}" for i in range(6)},"six lanes")
    expect(sum(t["cpu_min"] for t in lanes.values())<=24 and all(0<=t["cpu_min"]<=t["cpu_max"]<=24 and t["gpu_GB_total"]>=0 for t in lanes.values()),"cpu lease or gpu amount")
    expect(sum(t["gpu_GB_total"] for t in lanes.values())<=92,"GPU budget")
    expect(g["wall_deadline"] is None,"wall deadline")
    nodes=g["nodes"]
    dag={k:v["needs"] for k,v in nodes.items()}
    for k,v in nodes.items():
        expect(v["lane"] in lanes and set(v["needs"])<=nodes.keys(),k)
        expect(set(v["on"])=={"pass","fail","plateau","infra_error"} and all(v["on"].values()),"incomplete routing "+k)
    order=list(TopologicalSorter(dag).static_order())
    roots=[k for k in order if not dag[k]]
    expect(roots==["N0.1"],"live preflight first")
    ready=[k for k in order if dag[k]==roots]
    expect(w["after"]==roots[0] and sorted(w["nodes"])==sorted(ready),"stale first wave")
    expect(dag["J5"]==g["gates"]["J5"]==["J1","J2","J3"] and dag["N3.5"]==["J5"],"S2 needs confirmed J5")
    expect(dag["J3"]==["N3.1"] and all(nodes[k]["require_confirmed"] for k in ["J1","J2","J3","J4","J5","N3.5"]),"confirmation")
    b=g["budgets"]
    expect(len(b["sensor_groups"])==4 and set(b["sensor_groups"])=={"W","WC","WL","WCL"},"sensor factorial")
    return dict(offline_only=True,node_count=len(nodes),after_preflight=ready,teachers_first=4*b["first_per_task"],
                teachers_including_first=4*b["cumulative_per_task"],branch_trajectories=2*b["anchors_per_window"]*b["branches_including_ref"],
                sensor_trials_per_seed=4*b["sensor_runs_each"],leases_checked=False,executed=0)

if __name__=="__main__":
    print(json.dumps(validate(*(json.loads((ROOT/"config"/p).read_text()) for p in ("mm11_dag.yaml","mm11_first_wave.json"))),indent=2))
