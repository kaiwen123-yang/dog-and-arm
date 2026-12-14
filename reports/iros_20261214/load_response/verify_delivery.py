"""Audit the published P6-DR01 evidence on D54. No new integration or training."""
import json
from pathlib import Path
from collections import Counter
from hashlib import sha256
from xml.etree import ElementTree
from scenarios import design,LAWS,PROFILES
from interaction import analyze
from effects import summarize
from review import main as review,source_key
from plot_panel import render

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def run():
    if not __debug__:
        raise RuntimeError("enable assertions")
    for k in ('iros','long_term'):
        a=read('direction.json')
        assert sum(a[k]["work_points"].values())==a["work_share"][k]
    assert read("manifest.json")['roots']==design()
    trials=read("trials.json")
    controls=read("controls.json")
    complete=read("complete.json")
    plain=read("baseline.json")
    assert len(controls)==10 and len(trials)==128
    assert {a['code']for a in controls+trials}=={source_key()}=={complete["source"]}
    assert {r['env']for r in controls}=={80,81,82,83,84,85,86,99}
    assert len({r['initial']for r in controls})==1
    assert all(r["law"]=="p6" for r in controls)
    assert complete['state']=='drained' and complete['receipts']==138
    assert complete["trained_steps"]==0
    assert read('gate.json')['equal'] is True
    nom=next(r for r in controls if r["env"]==99)
    assert nom['steps']==plain['physics_steps']==complete['p6_plain_steps']
    assert nom['peak_N']==plain['max_door_force_N'] and nom['tcp_mm']==plain['max_grip_error_m']*1000
    assert nom['door_deg']==plain['final_deg'] and nom['pass_p6']==plain['task_success']
    assert sum(r['steps']for r in controls)==complete['control_steps']
    assert sum(r['steps']for r in trials)==complete['panel_steps']
    assert all(r['events']==[list(v)for v in r['events']] for r in trials)
    assert review(trials)==read('summary.json')
    assert analyze(trials)==read('interaction.json')
    assert summarize(trials)==read('effects.json')
    assert render(trials).strip()==(HERE/'panel.svg').read_text().strip()
    ElementTree.fromstring(render(trials))
    print("Receipt counts, nominal identity, paired prefixes, load schedule, signed contrasts, SVG and totals verified.")
    print("Whole P6 runs:",1+len(controls)+len(trials))
    print("Native steps:",sum(complete[k]for k in ("p6_plain_steps","control_steps","panel_steps")))


if __name__=="__main__":run()

