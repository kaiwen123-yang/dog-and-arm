"""Synthetic tests for SMV's evidence checks. No real trials or robot actions."""
import unittest

from .compose import Permission, arm_path, choose
from .contract import BOUNDS, EVENTS, TASKS, rollout, transition
from .fidelity import contrast_four, projected_cosine, summary
from .paired import digest, score
from .sensor_matrix import CELLS, compare, line_information, sensor_jobs


def fixture(window="settle_grasp", scope="P", split="dev", counts=(88, 91, 100)):
    """counts gives consecutive successes or explicit winning index sets."""
    n = 128 if split == "dev" else 512
    roles = ("supervised", "stop_gradient", "refined")
    identity = dict(seed=2101, window=window, scope=scope, split=split)
    identity.update({k: digest(k) for k in ("parent", "judge", "dataset", "actuator", "budget", "architecture")})
    m = dict(identity, policies={k: digest(k) for k in roles}, starts={})
    for k in ("wm", "critic", "language_audit", "gradient_audit", "split_audit"):
        m[k] = digest(k)
    for i in range(n):
        t = TASKS[i % 4]
        m["starts"][digest([split, i])] = dict(task=t, instruction=digest(t), parent_scene=digest([split, "scene", i]))
    if split == "test":
        m.update(freeze=digest("sealed"), single_use=True)
    m["manifest"] = digest(m)
    start, end = BOUNDS[window]
    info = {"P": "privileged_geometry", "O": "estimated", "O+": "estimated_body"}[scope]
    rows = []
    for role, count in zip(roles, counts):
        for i, (key, item) in enumerate(m["starts"].items()):
            passed = i < count if isinstance(count, int) else i in count
            rows.append(dict(identity, **item, initial=key, trace=digest([role, key]), audit=digest("audit"),
                             manifest=m["manifest"], policy=m["policies"][role], role=role, steps=50,
                             entry_tick=123 if start else 0, inherited=start, observations=info,
                             teacher=False, reference=False, judge_input=False, future=False,
                             reset=False, truncated=False, hardware=False, task_id_bypass=False,
                             evaluated=True, owner_audited=True, new_events=EVENTS[start:end if passed else end-1],
                             passed=passed, full_from_start=passed and not start, failure=None if passed else "timeout",
                             force_failure=False, safety_failure=False))
    return m, rows


class TestCommand(unittest.TestCase):
    def test_navigation_retains_arm_and_joint_has_base(self):
        nav = (.07, -.08) + (.1,)*7
        arm = (-.01, .02) + (.9,)*7
        for intent in ("approach", "settle", "reacquire"):
            cmd = choose(intent, nav, arm)
            self.assertEqual((cmd.high9, cmd.owners), (nav, ("navigation",)*9))
        self.assertEqual(choose("operate", nav, arm).high9, arm)
        ablation = choose("operate", nav, arm, "nav_base")
        self.assertEqual(ablation.high9, nav[:2] + arm[2:])
        self.assertEqual(ablation.owners, ("navigation",)*2 + ("manipulation",)*7)
        for bad in ((.08,)+nav[1:], nav[:-1], (float("nan"),)+nav[1:], nav*2):
            with self.assertRaises(ValueError):
                choose("approach", bad, arm)

    def test_interpolation_no_initial_or_final_jump(self):
        a, b = (0.,)*6, (1., -1., .7, .4, 0., .3)
        path = arm_path(a, b)
        self.assertEqual(len(path), 10)
        self.assertEqual(path[-1], b)
        for i, q in enumerate(path, 1):
            self.assertAlmostEqual(q[1], -.1*i)
        self.assertEqual(arm_path(a, b, False), (b,)*10)
        for invalid in ((a, b, 1), (a[:-1], b, True), (a, (float("inf"),)*6, True)):
            with self.assertRaises(ValueError):
                arm_path(*invalid)

    def test_preclosure_needs_overlap_and_revokes(self):
        ok = dict(fresh=True, parked=True, stationary=True, tcp_aligned=True,
                  fingers_aligned=True, confidence_ok=True)
        p, allow = Permission().observe(**ok, required_ticks=2)
        self.assertFalse(allow)
        p, allow = p.observe(**ok, required_ticks=2)
        self.assertTrue(allow)
        for key in ok:
            revoked, allow = p.observe(**dict(ok, **{key:False}), required_ticks=2)
            self.assertEqual((revoked.consecutive, allow), (0, False))
            self.assertFalse(revoked.observe(**ok, required_ticks=2)[1])
        for bad in (0, True, 2.5):
            with self.assertRaises(ValueError):
                p.observe(**ok, required_ticks=bad)


class TestEvidence(unittest.TestCase):
    def test_short_terminal_transition_keeps_first_substep_peak(self):
        r = {k:digest(k) for k in ("clocked_observation", "instruction", "state", "next_state",
                                   "controller", "mask", "raw_shard")}
        r.update(substeps=2, done=True, action_dim=9, commanded=[0.]*9, post_clamp=[0.]*9,
                 low_level=[0.]*23, owners=["actor"]*9, net_force=[6.07, 1.2], arm_targets=[[0.]*6]*2,
                 image_tick=8, tick=10)
        self.assertEqual(transition(r), 6.07)
        for change in (dict(done=False), dict(image_tick=11), dict(owners=[""]*9), dict(action_dim=12),
                       dict(low_level=[0.]*22), dict(net_force=[1.2]), dict(arm_targets=[[0.]*6]),
                       dict(next_state=""), dict(commanded=[float("nan")]*9), dict(substeps=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                transition(dict(r, **change))

    def test_permissions_and_event_boundaries(self):
        m, rows = fixture()
        r = rows[0]
        self.assertTrue(rollout(r, m, r["role"]))
        for key in ("teacher", "reference", "judge_input", "future", "reset", "truncated", "hardware", "task_id_bypass"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rollout(dict(r, **{key:True}), m, r["role"])
        for change in (dict(observations="estimated"), dict(owner_audited=False), dict(inherited=0),
                       dict(new_events=["grasp"]), dict(entry_tick=0), dict(full_from_start=True),
                       dict(new_events=EVENTS[2:5]), dict(passed=False), dict(safety_failure=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rollout(dict(r, **change), m, r["role"])
        failed = rows[-1]
        self.assertFalse(rollout(failed, m, failed["role"]))
        for change in (dict(failure=""), dict(force_failure=True, safety_failure=False)):
            with self.assertRaises(ValueError):
                rollout(dict(failed, **change), m, failed["role"])

    def test_incomplete_unpaired_duplicate_or_stale(self):
        m, r = fixture()
        for broken in (r[:-1], r+[r[0]], r[1:]+[r[1]]):
            with self.assertRaises(ValueError):
                score(m, broken)
        for change in (dict(trace=r[1]["trace"]), dict(instruction=digest("other")),
                       dict(policy=digest("other")), dict(parent_scene=digest("other")),
                       dict(task=TASKS[1]), dict(manifest=digest("other"))):
            with self.assertRaises(ValueError):
                score(m, [dict(r[0], **change), *r[1:]])
        with self.assertRaises(ValueError):
            score(dict(m, wm=digest("unregistered change")), r)

    def test_scope_separation(self):
        with self.assertRaises(ValueError):
            score(*fixture(scope="O"))
        m, rows = fixture("full", "O+")
        self.assertEqual(score(m, rows)["counts_only"], {})
        with self.assertRaises(ValueError):
            score(m, [dict(rows[0], observations="estimated"), *rows[1:]])


class TestMatchedThresholds(unittest.TestCase):
    def test_segment_rescues_and_regressions(self):
        m, rows = fixture(counts=(set(range(1, 89)), 91, set(range(101))-{87}))
        card = score(m, reversed(rows))
        self.assertEqual(card["paired_vs_supervised"], dict(rescues=13, regressions=1, delta=12))
        self.assertEqual(card["paired_vs_stopped"]["delta"], 9)
        self.assertTrue(card["counts_only"]["J1_counts"])
        for bc, refined in ((89, 100), (87, 99)):
            self.assertFalse(score(*fixture(counts=(bc, 92, refined)))["counts_only"]["J1_counts"])

    def test_pull_floor_and_ceiling(self):
        pull = [i for i in range(128) if i%4 < 2]
        push = [i for i in range(128) if i%4 >= 2]
        for n in (39, 40):
            wins = set(pull[:n] + push[:100-n])
            card = score(*fixture(counts=(88, 91, wins)))
            self.assertEqual(card["counts_only"]["J1_counts"], n==40)
        card = score(*fixture(counts=(117, 117, 128)))
        self.assertTrue(card["gain_ceiling_conflict"])
        self.assertFalse(card["counts_only"]["J1_counts"])

    def test_grasp_release_force_rate(self):
        for split, count, allowed in (("dev", 120, 1), ("test", 480, 5)):
            m, rows = fixture("grasp_release", split=split, counts=(40, 41, count))
            for r in rows[-allowed:]:
                r.update(force_failure=True, safety_failure=True, failure="overload")
            self.assertTrue(score(m, rows)["counts_only"]["J2_counts"])
            rows[-allowed-1].update(force_failure=True, safety_failure=True, failure="overload")
            self.assertFalse(score(m, rows)["counts_only"]["J2_counts"])
        self.assertFalse(score(*fixture("grasp_release", counts=(40, 41, 119)))["counts_only"]["J2_counts"])

    def test_full_p_supervision_and_refinement_independent(self):
        for bc, final, j3, s2 in ((31, 114, False, False), (32, 114, True, False),
                                  (107, 115, True, True), (108, 115, True, False)):
            card = score(*fixture("full", counts=(bc, 91, final)))
            self.assertEqual(card["counts_only"], dict(J3_counts=j3, S2_counts=s2))

    def test_blind_onsite_nominal(self):
        m, rows = fixture("full", "O", "test", (420, 430, 487))
        self.assertTrue(score(m, rows)["counts_only"]["S3_nominal_counts"])
        with self.assertRaises(ValueError):
            score(dict(m, single_use=False), rows)
        rows[-1].update(safety_failure=True, failure="collision")
        self.assertFalse(score(m, rows)["counts_only"]["S3_nominal_counts"])
        weak = set(range(512)) - set(range(0,52,4))
        card = score(*fixture("full", "O", "test", (420, 430, weak)))
        self.assertEqual(card["stats"]["refined"]["by_task"]["pull15"], 115)
        self.assertFalse(card["counts_only"]["S3_nominal_counts"])
        for n in (460, 461, 486):
            card = score(*fixture("full", "O", "test", (420, 430, n)))
            self.assertEqual(card["counts_only"]["O_full_counts"], n>=461)
            self.assertFalse(card["counts_only"]["S3_nominal_counts"])


class TestFidelity(unittest.TestCase):
    def test_projection_and_low_signal(self):
        probes = [dict(direction=i, epsilon=.01, model_directional=i+1., native_plus=(i+1.)*.01,
                       native_minus=-(i+1.)*.01, same_mode=True, unclipped=True, full_window=True,
                       identical_parent=True) for i in range(8)]
        good = projected_cosine(probes, 1e-8)
        self.assertAlmostEqual(good["cosine"], 1.)
        bad = projected_cosine([dict(p, model_directional=-p["model_directional"]) for p in probes], 1e-8)
        self.assertAlmostEqual(bad["cosine"], -1.)
        weak = projected_cosine([dict(p, native_plus=1e-15, native_minus=0) for p in probes], 1e-8)
        self.assertFalse(weak["eligible"])
        self.assertIsNone(weak["cosine"])
        self.assertIsNone(summary([weak])["median"])
        self.assertEqual(summary([good, bad, weak]), dict(n=3, eligible=2, median=0.))
        for flag in ("same_mode", "unclipped", "full_window", "identical_parent"):
            card = projected_cosine([dict(probes[0], **{flag:False}), *probes[1:]], 1e-8)
            self.assertEqual((card["smooth"], card["separate"], card["eligible"]), (7,1,False))
        for invalid in (probes+[probes[0]], [dict(probes[0], epsilon=0)], [dict(probes[0], native_plus=float("nan"))]):
            with self.assertRaises(ValueError):
                projected_cosine(invalid, 0.)

    def test_four_way_and_ties(self):
        c = contrast_four([1,3,4,2], [11,13,14,12])
        self.assertEqual(c, dict(gain_mae=0., tau_b=1., top_correct=True, chosen_over_parent=3))
        c = contrast_four([1,2,3,4], [4,3,2,1])
        self.assertEqual((c["top_correct"], c["chosen_over_parent"], c["tau_b"]), (False,-3,-1.))
        c = contrast_four([1,1,1,1.01], [1,2,3,4], tie=.02)
        self.assertIsNone(c["top_correct"])
        self.assertIsNone(c["tau_b"])
        self.assertIsNone(c["chosen_over_parent"])
        with self.assertRaises(ValueError):
            contrast_four([1,2,3], [1,2,3,4])


class TestSensors(unittest.TestCase):
    def setUp(self):
        self.rows = []
        wins = {"W": {0,1}, "WC": {0,2}, "WL": {0,1,2}, "WCL": {0,1,2,3}}
        for c, (camera, lidar) in CELLS.items():
            for i,t in enumerate(TASKS):
                self.rows.append(dict(sensor=c, initial=digest(i), trace=digest([i,c]), task=t, instruction=digest(t),
                                      seed=2101, audited=True, body_camera=camera, body_lidar=lidar, wrist_rgbd=True,
                                      odometry=digest("odo"), controller=digest("control"), training_set=digest("train"),
                                      split="dev", actuator=digest("act"), evaluation=digest("judge"),
                                      approach=True, settle=True, grasp=True, complete=i in wins[c],
                                      wrong_arm=False, collision=False))

    def test_sensor_interaction(self):
        jobs = sensor_jobs()
        self.assertEqual({x["sensor"] for x in jobs}, {"W","WC","WL","WCL"})
        self.assertEqual(sum(x["rollouts"] for x in jobs), 512)
        result = compare(reversed(self.rows), per_task=1)
        m = result["all"]["complete"]
        self.assertEqual(m["counts"], dict(W=2, WC=2, WL=3, WCL=4))
        self.assertEqual(m["paired_vs_wrist"]["WC"], dict(gained=1,lost=1))
        self.assertAlmostEqual(m["interaction_pp"], 25.)
        self.assertEqual(result["pull25"]["complete"]["paired_vs_wrist"]["WC"]["lost"], 1)

    def test_unmatched_inputs_or_impossible_funnel(self):
        for change in (dict(wrist_rgbd=False), dict(body_camera=True), dict(body_lidar=True), dict(odometry="other"),
                       dict(initial=digest("other")), dict(instruction=digest("other")), dict(audited=False),
                       dict(settle=False), dict(trace=self.rows[1]["trace"]), dict(seed=2102)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare([dict(self.rows[0], **change), *self.rows[1:]], per_task=1)
        with self.assertRaises(ValueError):
            compare(self.rows[:-1], per_task=1)

    def test_lidar_line_cannot_constrain_tangent(self):
        d = line_information((3.,4.))
        self.assertEqual(d["rank"], 1)
        self.assertEqual(d["invisible_translation"], (-.8,.6))
        self.assertEqual(line_information((3.,4.), True)["rank"], 2)
        with self.assertRaises(ValueError):
            line_information((0.,0.))
