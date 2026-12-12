"""Read-only D54 audit. Run locally on the host with raw trajectories or over SSH via python -B -.

Redirect stdout on the user's machine to video_trace_check.csv, UTF-8.
Regenerates statistics for the named subsets only. No physics, frames, or training.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(path):
    r = json.loads((path / "result.json").read_bytes())
    trace = path / "trace.npz"
    assert sha(trace) == r["trace"]
    assert sha(path.parent / "plan.json") == r["plan"]
    with np.load(trace, allow_pickle=False) as z:
        a = z["signals"]
        if path.parent.name == 'recovery':
            exposures, aux = z["exposure"], z["aux"]
    n = len(a)
    ends = [e["end_step"] for e in r["event_log"]]
    assert n == r["steps"] and len(ends) == r["events"]
    assert np.array_equal(np.searchsorted(ends, np.arange(n), side="right"), a[:, 0])
    assert r["full"] == (len(ends) == 12 and not r["first_failure"])
    loaded = np.where((a[:, 0] == 4) | (a[:, 0] == 5))[0]
    stop = r["first_failure"] or {}
    if stop:
        assert stop["step"] == n and abs(stop["tcp_handle_m"] - a[-1, 2]) < 1.e-9
    row = dict(group=path.parent.name, case=path.name, task=r["task"], root=r["root"],
               trace=r["trace"], events=r["events"], verdict=stop.get("reason", "pass"),
               phase=stop.get("phase", "complete"), terminal_s=n/500, peak_N=a[:, 1].max(),
               **{f"E{i+1}_s": k/500 for i,k in enumerate(ends)})
    if path.parent.name == 'recovery':
        ticks = exposures[:,0].astype(int)
        sub = 10*ticks
        assert np.array_equal(ticks,np.arange(0,len(aux),5)) and sub[-1]<n
        assert len(exposures) == r["frames"]
        for stage,name in [(2,"reach"),(3,"grasp"),(4,"open"),(5,"hold")]:
            passed = exposures[a[sub,0] == stage]
            row[name+"_frames"] = len(passed)
            row[name+"_zero_grip"] = int(sum(passed[:,2] == 0))
            row[name+"_center_seen"] = int(sum(passed[:,3] > 0))
            row[name+"_fit"] = int(sum(aux[passed[:,0].astype(int),6] > 0))
        ix = r['detail']['trigger']
        if ix is not None:
            row["trigger_s"] = ix*.02
            if r['detail']['retry'] is not None:
                end = r['detail']['retry']
                frames = exposures[(ticks >= ix) & (ticks < end)]
                row["recheck_cam_frames"] = len(frames)
                row["recheck_cam_zero_grip"] = int(sum(frames[:,2] == 0))
                row["recheck_fits"] = int(sum(aux[ix:end,6]>0))
    if not len(loaded):
        return row
    u = a[loaded]
    detailed = u.shape[1] >= 19
    gaps = u[:, 2] * 1000
    bad = np.flatnonzero((u[:, 1] > 6) | (u[:, 2] > .005) | (u[:, 4] > .02) | (u[:, 5] > 2))
    if len(bad):
        assert len(bad) == 1 and loaded[bad[0]] + 1 == n and row["verdict"] != "pass"
    row.update(max_tcp_mm=gaps.max(), loaded_peak_N=u[:, 1].max(),
               loaded_not_both=int(sum(u[:, 6] == 0)), end_load_tcp_mm=gaps[-1],
               end_load_N=u[-1, 1], end_load_angle_deg=u[-1, 3],
               end_load_zone_mm=u[-1, 4]*1000, end_load_yaw_deg=u[-1, 5])
    if detailed:
        assert np.allclose(np.linalg.norm(u[:,8:11], axis=1), u[:,2], rtol=1e-6,atol=1.e-8)
        row.update(loaded_no_support=int(sum(u[:, 17] == 0)), tangent_end_mm=u[-1,8]*1000,
                   radial_end_mm=u[-1,9]*1000, z_end_mm=u[-1,10]*1000,
                   end_speed_rad_s=u[-1,13], over_speed_hold_steps=int(sum((u[:,0] == 5) & (abs(u[:,13]) >= .01))))
    if len(ends) >= 5:
        e = ends[4]
        row.update(E5_tcp_mm=a[e-1,2]*1000, E5_deg=a[e-1,3], E5_N=a[e-1,1],
                   hold_time_ms=2*((ends[5] if len(ends)>=6 else n) - e))
        if detailed:
            row["E5_speed_rad_s"] = a[e-1,13]
            settled = np.flatnonzero((u[:,0]==5) & (abs(u[:,13])<.01))
            if len(settled):
                row["E5_to_first_slow_substep_ms"] = 2*(loaded[settled[0]]+1-e)
            if len(ends)>=6:
                assert np.all(abs(a[ends[5]-250:ends[5],13])<.01)
    for threshold,tag in [(4.,"4"),(4.5,"4p5"),(4.8,"4p8"),(4.9,"4p9")]:
        idx = np.flatnonzero(gaps >= threshold)
        if len(idx):
            row[f"first_{tag}_to_load_end_ms"] = 2*(loaded[-1]-loaded[idx[0]])
            row[f"last_run_{tag}_ms"] = int(len(gaps)-np.flatnonzero(np.r_[True,gaps<threshold])[-1])*2
    if stop:
        for ms in [1000,500,200,100,20,2,0]:
            if len(loaded) > ms//2:
                v = u[-1-ms//2]
                row[f"gap_minus{ms}ms"] = v[2]*1000
                row[f"force_minus{ms}ms"] = v[1]
    return row


if __name__ == "__main__":
    top = Path("/root/autodl-tmp")
    dirs = {name: top / ("iros-"+name+"-20261212-01a26974") for name in ("train","track","stages")}
    groups = [("train","geo2","dev-*"), ("track","reg1","dev-*_K"),
              ("track","newpanel","dev-*_K"), ("track","joint","dev-*"),
              ("stages","recovery","dev-*")]
    rows = []
    for name,group,pattern in groups:
        folders = sorted(p for p in (dirs[name]/group).glob(pattern) if p.is_dir())
        assert folders,group
        rows.extend(summarize(p) for p in folders)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(sys.stdout, fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
