"""Independent shoulder-to-wrist necessary test. Local only, uses NumPy.

The single-door model entries below were checked in both frozen MJBs.
This script never uses the IK solution, arm joint configuration or contacts
to predict a rejection. It compares with the finite screen only afterwards.
"""
from pathlib import Path
import csv
import json
import math
import numpy as np
from collections import Counter

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT/"stance_meta.json").read_text(encoding="utf-8"))
SHA = dict(pull="3b9160d484ea482c6eb0dc052e8ae9d229eeb3994db396e099ad5551cff07bba",
           push="aff5f6c36db21d33b948c6d492e524fb7f529d17cdd72d3ff456b5c7ab05af2b")
for side, digest in SHA.items():
    assert digest in META["sha256"].values()

# Link1/2 pivots coincide. Link4/5 pivots coincide. Joint6 rotates around +Z.
L = .28503 + math.hypot(.02198, .25575)
BACK = .0963 + .0045 + .115
beta6 = 2*math.atan2(.707106771713121, .707106790659974)
ERR = .00002 + 2*BACK*math.sin(.0002/2) + .0963*abs(math.pi/2-beta6)
assert ERR < .000064


def shoulder(spec, x, y, yaw):
    q = spec["measured_anchor"]
    w, a, b, c = q[3:7]
    R = np.array([[1-2*b*b-2*c*c,2*a*b-2*c*w,2*a*c+2*b*w],
                  [2*a*b+2*c*w,1-2*a*a-2*c*c,2*b*c-2*a*w],
                  [2*a*c-2*b*w,2*b*c+2*a*w,1-2*a*a-2*b*b]])
    assert np.linalg.norm(R.T @ R - np.eye(3)) < 1e-10
    dyaw = math.radians(spec["yaw_deg"] + yaw) - math.atan2(R[1,0], R[0,0])
    cz, sz = math.cos(dyaw), math.sin(dyaw)
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return np.array([spec["xyz"][0]+x*.001,spec["xyz"][1]+y*.001,q[2]]) + Rz @ R @ [.11,0,.2175]


def curve(side, x, y, yaw, deg):
    spec = META["inputs"][side]
    S = shoulder(spec,x,y,yaw)
    H = np.array(spec["origin"])
    rx, ry, rz = np.array(spec["handle"]) - H
    az, b, pitch = (0.,-1/6,0.) if side=="pull" else (125.,.5,20.)
    t = np.radians(np.atleast_1d(deg))
    a = np.radians(az) + b*t
    r = math.hypot(rx,ry)
    h = BACK*math.cos(math.radians(pitch))
    p = np.column_stack([rx*np.cos(t)-ry*np.sin(t), rx*np.sin(t)+ry*np.cos(t), np.full_like(t,rz)])
    v = np.column_stack([h*np.cos(a), h*np.sin(a), np.full_like(t,-BACK*math.sin(math.radians(pitch)))])
    z = H-S+p-v
    # f = 1/2 norm(z)^2. Its derivative is z dot z'.
    fp = z[:,0]*(-p[:,1]+b*v[:,1]) + z[:,1]*(p[:,0]-b*v[:,0])
    # Global upper bound on |f''| for a radian parameter over the entire arc.
    lip = (r+abs(b)*h)**2 + (np.linalg.norm(H-S)+np.linalg.norm([rx,ry,rz])+BACK)*(r+b*b*h)
    return 1000*(L-np.linalg.norm(z,axis=1)), fp, lip


def certify(side, x, y, yaw, goal):
    t = np.linspace(0,goal,goal*8+1)
    gaps, fp, lip = curve(side,x,y,yaw,t)
    sign = -1 if side=="pull" else 1
    lower_derivative = float((sign*fp).min() - lip*math.radians(.125)/2)
    if lower_derivative <= 0:
        raise ValueError("Unable to certify the monotone distance for this geometry")
    minimum = float(gaps[0] if side=="pull" else gaps[-1])
    crossing = None
    if gaps[0]*gaps[-1] < 0:
        lo,hi = 0.,float(goal)
        for _ in range(34):
            mid = (lo+hi)/2
            gm = curve(side,x,y,yaw,mid)[0][0]
            if gm*gaps[0]>0:
                lo = mid
            else:
                hi = mid
        crossing = round((lo+hi)/2,6)
    return dict(start_mm=round(float(gaps[0]),6),end_mm=round(float(gaps[-1]),6),
                bound_mm=round(minimum,6),certified_reject=int(minimum < -ERR*1000),
                derivative_abs_lower=round(lower_derivative,8),zero_crossing_deg=crossing)


def main():
    out = []
    outside = Counter()
    with (ROOT/"stance_grid.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            if row["in_zone"]!="1":
                # Necessity at the endpoints alone; do not extrapolate in-zone monotonicity.
                goal = int(row["goal_deg"])
                gaps = curve(row["side"],float(row["x_mm"]),float(row["y_mm"]),
                             float(row["yaw_deg"]),[0,goal])[0]
                outcome = "pass" if row["complete"]=="1" else row["first_issue"].split("/")[1]
                outside[(row["side"],goal,bool(min(gaps)<-1000*ERR),outcome)] += 1
                continue
            k = {key:row[key] for key in ("side","goal_deg","x_mm","y_mm","yaw_deg")}
            check = certify(k["side"],float(k["x_mm"]),float(k["y_mm"]),float(k["yaw_deg"]),int(k["goal_deg"]))
            out.append(dict(**k,**check,scan_complete=int(row["complete"])))
    print("R, backoff and tolerance (mm)",L*1000, BACK*1000, ERR*1000)
    print("checked",len(out),"strict monotonicity lower bound",min(r["derivative_abs_lower"] for r in out))
    print("outside zone (side, goal, endpoint rejection, screen outcome)",dict(outside))
    assert sum(outside.values())==1600
    for side in ("pull","push"):
        for goal in ("15","25"):
            rows = [r for r in out if r["side"]==side and r["goal_deg"]==goal]
            assert len(rows)==245
            print(side,goal,"reject",sum(r["certified_reject"] for r in rows),
                  "discordant",sum(r["certified_reject"]==r["scan_complete"] for r in rows))
    with (ROOT/"stance_bound.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
