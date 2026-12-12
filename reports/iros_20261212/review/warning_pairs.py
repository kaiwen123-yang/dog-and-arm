"""Offline timing/stratum audit of saved IROS recovery telemetry. No new simulation."""
from pathlib import Path
import json, hashlib, statistics, csv
from collections import Counter
OUT=Path(__file__).resolve().parent
INP=OUT.parent/"IROS-腿臂协同开门"/"训练协同"/"D003"/"E-summary.json"
data=json.loads(INP.read_bytes())
assert not data["partial"] and data["read_only"]
summary={"source":str(INP.relative_to(OUT.parent)), "sha256":hashlib.sha256(INP.read_bytes()).hexdigest(),"trigger_tick_ms":20,"first_alarm_source":"E-summary.json only. Equal decisions indicate a shared yes/no, not equal onset or causal effect.","panels":{}}
long=[]
for panel,obj in data['panels'].items():
    original=obj["rows"]
    assert len(set((r["source"],r["key"]) for r in original))==len(original)
    rows=[r for r in original if r["eligible_ticks"]]
    assert all(r["category"] in {"TCP","success","force"} for r in rows)
    rec=summary['panels'][panel]={"N":len(original),"eligible":len(rows),"eligible_roots":len(set(r["root"] for r in rows)),"excluded":dict(Counter(r['category'] for r in original if not r["eligible_ticks"])),"strata":{}, "alarms":{}}
    for r in rows:
        rec["strata"].setdefault(r["task"]+'/'+r["load"],[]).append(r)
    rec['strata']={k:{"N":len(rs),"root_count":len({r["root"] for r in rs}),"cases":dict(Counter(r["category"] for r in rs)),"eligible_ticks":[min(r["eligible_ticks"] for r in rs),max(r["eligible_ticks"] for r in rs)]} for k,rs in sorted(rec['strata'].items())}
    for k,tau in data['timer_ticks'].items():
        cells=Counter()
        ms=[]
        for r in rows:
            sig=r['thresholds'][k];timer=r['timer'][k]
            if timer is not None:assert timer==r["start"]+tau
            if r['category']!='success':
                for t,kind in [(sig,'thresholds'),(timer,'timer')]:
                    if t is not None: assert abs((r['terminal_step']-10*t)*.002-r[kind+'_lead_s'][k])<1e-8
            flag=(sig is not None,timer is not None)
            diff=20*(sig-timer) if all(flag) else None
            if diff is not None and r["category"]=="TCP":ms.append(diff)
            cells[f"{r['category']}/"+{(0,0):"none",(0,1):"timer_only",(1,0):"impulse_only",(1,1):"both"}[flag]]+=1
            long.append(dict(panel=panel,source=r["source"],key=r["key"],root=r['root'],task=r["task"],arm=r["arm"],load=r["load"],category=r["category"],eligible_ticks=r["eligible_ticks"],impulse_Ns=k,impulse_first_tick=sig,timer_first_tick=timer,impulse_minus_timer_ms=diff,impulse_lead_s=r["thresholds_lead_s"][k],timer_lead_s=r["timer_lead_s"][k]))
        rec["alarms"][k]={"timer_ticks":tau, "pairs":dict(cells), "discordant":sum(n for c,n in cells.items() if c.endswith("_only")), "TCP_impulse_minus_timer_ms_min_med_max":[min(ms),statistics.median(ms),max(ms)] if ms else None}
    if panel=="recovery":
        assert all((r["task"]=="pull25")==(r["category"]=="TCP") for r in rows)
        assert all(r["load"]=="mid" for r in rows)
        assert all((r["task"]=="push15")==(r["thresholds"]["10"] is None) for r in rows)
        assert len({(r["root"],r["arm"].split("/")[0]) for r in rows})==24
        assert all(rec["alarms"][k]["discordant"]==0 for k in ("8","10"))
with (OUT/'warning_pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,list(long[0]));w.writeheader();w.writerows(long)
(OUT/'warning_pairs.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print(json.dumps(summary,indent=1,ensure_ascii=True))
