"""P6 station screen on read-only MJBs and verified MM09 train trajectories.

Run locally with python -B stance_scan.py [--quick]. The SSH worker receives
only this script over stdin. Its stdout is JSON, all outputs are local.
No physics integration, renderer, controller service or accelerator is used.
"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys


def local():
    src = Path(__file__).resolve()
    run = ["ssh", "-o", "BatchMode=yes", "d54",
           "cd /root/autodl-tmp/dog-and-arm-mm10-replan && "
           "source /root/autodl-tmp/mm10-replan-20261211/env.sh && "
           "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
           "NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' && "
           "nice -n 19 python -B -" + (" --quick" if QUICK else "")]
    resp = subprocess.run(run, input=src.read_bytes(), stdout=subprocess.PIPE, check=True)
    data = json.loads(resp.stdout)
    if QUICK:
        print(json.dumps(data, indent=1))
        return
    for group in ["grid", "profile", "checks", "stress"]:
        rows = data.pop(group)
        with src.with_name(f"stance_{group}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    data["script_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    src.with_name("stance_meta.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data["counts"], indent=2))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rounded(value):
    return None if value is None else round(float(value), 6)


class Study:
    def __init__(self, side):
        self.side = side
        model_path = OLD / "B/native-models" / (side + ".mjb")
        use_file(model_path, LOCK["models"][side])
        m = self.m = mj.MjModel.from_binary_path(str(model_path))
        d = self.d = mj.MjData(m)
        self.cfg = cfg = settings(side, 1)
        self.xyz = np.array(cfg["base_xyz_m"])
        self.yaw = cfg["base_yaw_rad"]
        self.park = self.xyz[:2] - cfg["travel_m"] * np.array([np.cos(self.yaw), np.sin(self.yaw)])
        self.arm = arm = Arm(m, d, cfg)
        self.ik = arm.ik
        self.q, self.v = arm.ik.q, arm.ik.v
        self.home = m.key("home").qpos[self.q].copy()
        self.jaw = [m.joint("piper_gripper_joint" + str(i)).qposadr.item() for i in (1, 2)]
        grip = m.geom(cfg["handle_site"] + "_grip").id
        self.allowed = set()
        for i in (1, 2):
            g = m.geom(f"piper_gripper_link{i}_collision_0").id
            self.allowed.add(tuple(sorted((g, grip))))
        self.floor = m.geom("preview_floor").id
        self.wheels = {i for i in range(m.ngeom) if "FOOT_LINK" in m.body(m.geom_bodyid[i]).name}
        active = np.flatnonzero(m.geom_contype | m.geom_conaffinity)
        base = [i for i in active if m.body(m.geom_bodyid[i]).name.startswith("m1_")]
        door = [i for i in active if m.geom(i).name.startswith("door_single_")]
        assert len(base) == 16 and len(door) == 10
        self.u, self.vv = np.array(list(itertools.product(base, door))).T
        self.jp, self.jr = np.zeros((2, 3, m.nv))
        self.other_anchor = self.check_trace(0 if side == "pull" else 2)
        self.anchor = self.check_trace(1 if side == "pull" else 3)
        d.qpos[:] = self.anchor
        d.qpos[arm.hinge_q] = 0.
        mj.mj_kinematics(m, d)
        self.site = d.site_xpos[arm.handle_id].copy()
        self.pivot = d.xanchor[arm.hinge].copy()
        OUT["inputs"][side] = dict(xyz=self.xyz.tolist(), yaw_deg=math.degrees(self.yaw),
                                   measured_anchor=self.anchor.tolist(), origin=self.pivot.tolist(),
                                   handle=self.site.tolist(), ranges=self.ik.bounds.tolist())

    def check_trace(self, i):
        a = OLD / "jobs" / f"clean-{i:04}"
        job = json.loads((a / "result.json").read_text())
        path = a / "motion.npz"
        use_file(path, job["files"]["motion.npz"])
        assert job["success"] and job["mode"] == "clean" and job["split"] == "train"
        assert job["task"].startswith(self.side) and job["events"] == 12
        with np.load(path) as z:
            qpos, times = z["qpos"], z["t"]
        events = {e["phase"]: e["time_s"] for e in job["event_log"]}
        j, k = [int(np.searchsorted(times + 1e-9, events[name])) for name in ("grasp", "hold")]
        assert np.max(np.abs(np.diff(times[j:k+1]) - .02)) < 1e-6
        m, d, arm = self.m, self.d, self.arm
        vals = []
        for h, x in enumerate(qpos[j:k+1]):
            d.qpos[:] = x
            mj.mj_kinematics(m, d)
            ang = np.rad2deg(x[arm.hinge_q])
            p, R = arm._tool_pose(d, ang)
            ep = np.linalg.norm(d.site_xpos[arm.grasp_id] - p)
            er = Rotation.from_matrix(R @ d.site_xmat[arm.grasp_id].reshape(3, 3).T).magnitude()
            if h == 0:
                p0, hinge = p.copy(), d.xanchor[arm.hinge].copy()
                a0 = ang
            reference = hinge + Rotation.from_euler("z", ang-a0, degrees=True).apply(p0-hinge)
            vals.append([ep*1000, np.rad2deg(er), np.linalg.norm(p-reference)*1000])
        ep, er, pivot_err = np.max(vals, axis=0)
        assert pivot_err < 1e-7 and ep < 5
        # Solve an independent nominal target at the measured grasp pose.
        d.qpos[:] = qpos[j]
        mj.mj_kinematics(m, d)
        self.ik.d.qpos[:] = qpos[j]
        qq, pe, re = self.ik.solve(*arm._tool_pose(d, a0), qpos[j, self.q], 35)
        assert pe < 2e-5 and re < 2e-4
        OUT["checks"].append(dict(task=job["task"], draw=job["draw"], first=j, last=k,
                                  n=len(vals), first_angle=rounded(a0), last_angle=rounded(ang),
                                  peak_tcp_mm=rounded(ep), peak_rot_deg=rounded(er),
                                  pivot_err_mm=float(pivot_err), ik_mm=rounded(pe*1e3),
                                  ik_deg=rounded(np.rad2deg(re)),
                                  grasp_delta_q_deg=rounded(np.max(np.rad2deg(abs(qq-qpos[j,self.q]))))))
        return qpos[j].copy()

    def pose(self, x, y, yaw, u=1.):
        # The parking endpoint is constant even if we vary the station.
        self.d.qpos[:2] = self.park + u * (self.xyz[:2] + np.array([x,y]) / 1000 - self.park)
        self.d.qpos[3:7] = (Rotation.from_euler("z", self.yaw + np.radians(u*yaw) - self.root_yaw)
                             * self.root).as_quat()[[3,0,1,2]]

    def base_gap(self):
        # AABB lower bound only prunes pairs. Evaluate signed distance on the original geoms.
        m, d = self.m, self.d
        rot = d.geom_xmat.reshape(-1,3,3)
        center = d.geom_xpos + np.einsum("ijk,ik->ij", rot, m.geom_aabb[:,:3])
        half = np.einsum("ijk,ik->ij", abs(rot), m.geom_aabb[:,3:])
        u, v = self.u, self.vv
        sep = (abs(center[u]-center[v]) - half[u] - half[v]).clip(min=0.)
        bound = np.einsum("ij,ij->i", sep, sep)
        best = 2.
        for i in np.argsort(bound):
            if best > 0 and bound[i] > best**2:
                break
            if best <= 0 and bound[i] > 0:
                break
            dist = mj.mj_geomDistance(m, d, u[i], v[i], 2., None)
            if dist < best:
                pair, best = f"{u[i]}-{v[i]}", dist
        return best * 1000., pair

    def collision(self, allow):
        for c in self.d.contact:
            pair = tuple(sorted((int(c.geom1), int(c.geom2))))
            if pair[0] == self.floor and pair[1] in self.wheels:
                continue
            if allow and pair in self.allowed:
                continue
            if c.dist <= 0:
                return f"{pair[0]}-{pair[1]}"
        return ""

    def response(self, q):
        # Exact local derivative at fixed world TCP orientation.
        mj.mj_jacSite(self.m, self.d, self.jp, self.jr, self.arm.grasp_id)
        J = np.vstack([self.jp[:,self.v], self.jr[:,self.v]])
        inv = np.linalg.inv(J)
        gain = np.rad2deg(np.linalg.norm(inv[:, :3], axis=1)) / 1000
        margin = np.rad2deg(np.minimum(q-self.ik.bounds[:,0], self.ik.bounds[:,1]-q))
        radius = self.d.site_xpos[self.arm.grasp_id] - self.pivot
        twist = [-radius[1], radius[0], 0., 0., 0., self.cfg["tool_yaw_door_ratio"]]
        speed = abs(inv @ twist) * np.radians(self.cfg["angle_rate_deg_s"])
        return (float(gain.max()), int(gain.argmax())+1, float(margin.min()),
                int(margin.argmin())+1, *np.rad2deg(np.max(abs(inv[:,:3]),axis=0))/1000,
                float(speed.max()), int(speed.argmax())+1)

    def verify_jacobian(self, stage, tag):
        m, d, idx = self.m, self.d, self.arm.grasp_id
        J = np.vstack([self.jp[:,self.v], self.jr[:,self.v]])
        tmp = self.ik.d
        pred = np.empty((6,6))
        h = 1e-6
        for i, joint in enumerate(self.q):
            tmp.qpos[:] = d.qpos
            tmp.qpos[joint] += h
            mj.mj_kinematics(m, tmp)
            p = tmp.site_xpos[idx].copy()
            R = tmp.site_xmat[idx].reshape(3,3).copy()
            tmp.qpos[joint] -= 2*h
            mj.mj_kinematics(m, tmp)
            pred[:3,i] = (p - tmp.site_xpos[idx])/(2*h)
            pred[3:,i] = Rotation.from_matrix(R @ tmp.site_xmat[idx].reshape(3,3).T).as_rotvec()/(2*h)
        err = float(abs(pred-J).max())
        assert err < 1e-7
        OUT["jacobian"][f"{self.side}_{tag}_{stage}"] = err

    def station(self, offset, scale=1, tag="grid", record=False):
        x,y,yaw = offset
        m,d,arm,cfg = self.m, self.d, self.arm, self.cfg
        d.qpos[:] = self.anchor
        self.root = Rotation.from_quat(self.anchor[[4,5,6,3]])
        self.root_yaw = self.root.as_euler("xyz")[2]
        self.pose(*offset)
        self.ik.d.qpos[:] = d.qpos
        q = np.array(cfg["ik_seed_rad"])
        row = dict(side=self.side,x_mm=rounded(x),y_mm=rounded(y),yaw_deg=rounded(yaw),
                   in_zone=int(math.hypot(x,y) <= 1000*cfg["position_tol_m"]+1e-7 and
                               abs(yaw) <= cfg["heading_tol_deg"]+1e-7),tag=tag)
        # One pass through 0..25, independent withdrawal branches from 15 and 25.
        errors = []
        worst = (0.,None,None)
        least = (1e3,None,None)
        base = (1e3,None,None)
        peak_step = 0.
        pose0 = False
        peak_rate = (0.,None,None)
        def test(stage, angle, z, width, allow=False, measure=False):
            nonlocal base
            d.qpos[arm.hinge_q] = math.radians(angle)
            d.qpos[self.q] = z
            d.qpos[self.jaw] = [width/2,-width/2]
            mj.mj_fwdPosition(m,d)
            bad = self.collision(allow)
            if bad:
                errors.append(f"{stage}/hit/{bad}")
            if measure:
                g, pair = self.base_gap()
                if g < base[0]:
                    base = (g,stage,pair)
            return bad

        def solve(stage, a, clear, ret=0., allow=False, opening=False):
            nonlocal q,worst,least,peak_step,pose0,peak_rate
            d.qpos[arm.hinge_q] = np.radians(a)
            mj.mj_kinematics(m,d)
            pos, rot = arm._tool_pose(d,a,clear,ret)
            z, pe, re = self.ik.solve(pos,rot,q,35)
            if pe >= 2e-5 or re >= 2e-4:
                errors.append(f"{stage}/ik")
                return False
            if stage != "pre":
                peak_step = max(peak_step, float(np.max(abs(np.rad2deg(z-q)))))
            q = z
            bad = test(stage,a,z,.022 if allow else cfg["open_width_m"],allow,opening)
            gain,j1,margin,j2,gx,gy,gz,rate,j3 = self.response(z)
            if gain > worst[0]:
                worst = gain, stage, j1
            if margin < least[0]:
                least = margin, stage, j2
            if opening and a == 0:
                pose0 = not bad
            if opening and rate > peak_rate[0]:
                peak_rate = rate, stage, j3
            if record:
                if stage in ("open0","open15","open25"):
                    self.verify_jacobian(stage,tag)
                OUT["profile"].append(dict(**row,stage=stage,angle_deg=rounded(a),gain_deg_mm=rounded(gain),
                    joint=j1,x_gain=rounded(gx),y_gain=rounded(gy),z_gain=rounded(gz),margin_deg=rounded(margin),
                    rate_rad_s=rounded(rate) if opening else None,
                    limit_joint=j2,min_base_gap_so_far_mm=rounded(base[0]),collision=bad,
                    **{f"q{i+1}_deg":rounded(v) for i,v in enumerate(np.rad2deg(q))}))
            return True

        def describe(goal, arc_ok, err, low, high, gap, jump):
            OUT["stress" if tag.startswith("stress") else "grid"].append(dict(**row,
                goal_deg=goal, grasp_pose=int(pose0), arc_path=int(arc_ok), complete=int(not err),
                first_issue=err[0] if err else "", margin_deg=rounded(low[0]) if low[1] else None,
                margin_at=low[1],limit_joint=low[2],gain_deg_mm=rounded(high[0]) if high[1] else None,
                gain_at=high[1],sensitive_joint=high[2],base_gap_mm=rounded(gap[0]),
                gap_at=gap[1],base_pair=gap[2],max_ik_step_deg=rounded(jump),
                open_rate_rad_s=rounded(peak_rate[0]) if peak_rate[1] else None,
                rate_at=peak_rate[1],rate_joint=peak_rate[2]))

        def line(n):
            return np.arange(1,n*scale+1)/(n*scale)

        for f in np.linspace(0,1,12*scale+1):
            self.pose(*offset,f)
            test(f"in{f:.3f}",0,self.home,.04,measure=True)
        ready = solve("pre",0,cfg["pregrasp_distance_m"])
        if ready:
            for f in line(16)[:-1]:
                test(f"unfold{f:.3f}",0,self.home+(q-self.home)*f,.04+.05*f)
            for f in line(8)[:-1]:
                ready = solve(f"reach{f:.3f}",0,(1-f)*cfg["pregrasp_distance_m"])
                if not ready:
                    break
        for goal in (15,25):
            if ready:
                for i in range(0 if goal == 15 else 15*scale+1,goal*scale+1):
                    a = i/scale
                    ready = solve(f"open{a:g}",a,0.,allow=True,opening=True)
                    if not ready:
                        break
                    if a == 0:
                        test("ready",0,q,.09)
            if not ready:
                describe(goal,False,errors,least,worst,base,peak_step)
                continue
            prefix = (q.copy(),worst,least,base,peak_step,list(errors))
            for u in line(4):
                test(f"release{u:.3f}",goal,q,.022+.068*u,allow=True)
            for f in line(8):
                if not solve(f"withdraw{goal}_{f:.3f}",goal,cfg["retreat_distance_m"]*f,f):
                    break
            else:
                fold = self.home.copy()
                fold[0] = q[0]
                for f in line(14):
                    test(f"fold{goal}_{f:.3f}",goal,q+f*(fold-q),.09-.05*.45*f)
                for f in line(10):
                    test(f"stow{goal}_{f:.3f}",goal,fold+f*(self.home-fold),.09-.05*(.45+.55*f))
                for u in line(12):
                    self.pose(*offset,1-u)
                    test(f"out{goal}_{u:.3f}",goal,self.home,.04,measure=True)
            describe(goal,not prefix[-1],errors,least,worst,base,peak_step)
            q,worst,least,base,peak_step,errors = prefix
            self.pose(*offset)


def use_file(path, expected=None):
    sha = digest(path)
    assert expected is None or sha == expected
    OUT["sha256"][str(path)] = sha


def remote():
    from collections import Counter
    assert mj.__version__ == "3.3.0"
    for p in ["scripts/p6_arm.py","scripts/p6_scene.py","scripts/p4_fixed_door.py",
              "learning/multimodal/judge.py","config/p4_pull_60.yaml","config/p4_push.yaml",
              "config/p5.yaml","config/p6_pull.yaml","config/p6_push.yaml"]:
        use_file(Path(p))
    for side in ("pull","push"):
        study = Study(side)
        coarse = set(itertools.product(range(-60,61,15),range(-60,61,15),range(-6,7,3)))
        inner = {(x,y,yaw) for x,y,yaw in itertools.product(range(-20,21,5),range(-20,21,5),range(-2,3))
                 if x*x+y*y<=400}
        grid = [(0,0,0),(-15,0,0),(15,0,0)] if QUICK else sorted(coarse | inner)
        for point in grid:
            study.station(point,record=point==(0,0,0))
        if not QUICK:
            stress(study)
    for side, goal, zone in itertools.product(("pull","push"),(15,25),(0,1)):
        rows = [r for r in OUT["grid"] if r["side"]==side and r["goal_deg"]==goal and r["in_zone"]==zone]
        OUT["counts"][f"{side}{goal}_in{zone}"] = dict(n=len(rows),
            pose=sum(r["grasp_pose"] for r in rows), arc=sum(r["arc_path"] for r in rows),
            full=sum(r["complete"] for r in rows),issues=Counter(r["first_issue"].split("/")[0] for r in rows))
    if QUICK:
        OUT["profile"] = []
    print(json.dumps(OUT, allow_nan=False))


def stress(study):
    # Frozen from quick probes, chosen before evaluation of perturbed stations.
    candidate = (10,0,0) if study.side=="pull" else (-5,-10,0)
    adverse = (-15,0,0) if study.side=="pull" else (15,0,0)
    outside = (-20,0,0) if study.side=="pull" else (20,0,0)
    for name, (x,y,yaw) in [("nominal",(0,0,0)),("proposed",candidate)]:
        for i in range(9):
            dx,dy = (0.,0.) if i==0 else (8*math.cos((i-1)*math.pi/4),8*math.sin((i-1)*math.pi/4))
            for w in (-.8,0.,.8):
                study.station((x+dx,y+dy,yaw+w),2,"stress_"+name,record=i==0 and w==0)
    for name,pt in [("bad",adverse),("edge",outside),("nominal",(0,0,0)),("proposed",candidate)]:
        study.station(pt,8,"stress_dense_"+name,record=False)
    study.anchor = study.other_anchor
    for name,pt in [("bad",adverse),("edge",outside),("nominal",(0,0,0)),("proposed",candidate)]:
        study.station(pt,2,"stress_other_"+name)


QUICK = "--quick" in sys.argv
if __name__ == "__main__" and __file__ != "<stdin>":
    local()
elif __name__ == "__main__":
    import numpy as np
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    from p6_arm import Arm
    from p6_scene import settings
    OLD = Path("/root/autodl-tmp/mm09-20261210")
    LOCK = json.loads((OLD.parent / "mm08-20261210/splits/lock.json").read_text())
    OUT = dict(sha256={},inputs={},counts={},grid=[],profile=[],checks=[],stress=[],jacobian={})
    remote()
