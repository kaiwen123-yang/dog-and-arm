"""python -m unittest discover -s scripts/mm09 -p 'test_flow.py' -v"""
import json
import unittest
from copy import deepcopy
from flow import PLAN, TASKS, nominations, pilot, plateau, replay, route, run_state, score


def rows():
    return [dict(task=TASKS[i % 4], draw=str(i), actor_sha="a"*64, family="V1-A", seed=1901,
                 rung=1, panel="G3", split="dev", terminal=True, inherited=2, events=2,
                 added=0, new_grip=False, assisted=False, official_score=False, physical_commands=0,
                 full_from_start=False, residual_sha=None, nearest_tcp_m=.12) for i in range(128)]


def sample(n=0):
    batch = rows()
    for r in batch[:n]:
        r.update(events=4, added=2, new_grip=True, nearest_tcp_m=.003)
    return score(batch, "locked-set", "policy-and-eval-definition")


class DecisionTests(unittest.TestCase):
    def test_replay(self):
        result = replay()
        self.assertEqual(len(result["branches"]), 9)
        self.assertEqual(result["proposed_state"], "dispatch")
        self.assertEqual(len(result["unique_work_types"]), 8)
        self.assertFalse(result["nominations"])

    def test_caps(self):
        p = json.loads(PLAN.read_text())
        c = p["caps"]
        self.assertEqual(sum(c["native_initial"].values()) + sum(c["native_conditional"].values())
                         + c["native_confirm_only"], c["native_total"])
        self.assertEqual(sum(p["cpu_slots"].values()), 25)
        self.assertIsNone(p["background"]["wallclock_deadline"])
        self.assertFalse(p["background"]["kill_timer"])

    def test_bad_rows(self):
        for patch in ({"draw": "1"}, {"task": "push25"}, {"inherited": 3}, {"new_grip": True},
                      {"terminal": False}, {"split": "confirmation"}, {"assisted": True},
                      {"actor_sha": "b"*64}, {"nearest_tcp_m": float("nan")}):
            batch = rows()
            batch[0].update(patch)
            with self.assertRaises(ValueError):
                score(batch, "cohort", "version")
        with self.assertRaises(ValueError):
            score(rows()[:32], "cohort", "version")

    def test_matched(self):
        seq = [dict(sample(), rung=i) for i in (1, 2, 3)]
        self.assertTrue(plateau(seq))
        for patch in ({"rung": 2}, {"n": 32}, {"cohort": "new"}, {"panel": "new"},
                      {"seed": 2}, {"version": "new"}, {"reach": 4}, {"progress": 4}, {"grip": 2}):
            self.assertFalse(plateau(seq[:2] + [dict(seq[-1], **patch)]))
        self.assertFalse(plateau(seq[:2]))

    def test_pilot_boundaries(self):
        self.assertEqual(pilot(13), "replay_codec_hold_and_relabel")
        self.assertEqual(pilot(14), "scale_dev")

    def test_once_only(self):
        seq = [dict(sample(), rung=i) for i in (1, 2, 3)]
        self.assertEqual(route(seq, {"V1-A": ["a", "b", "b"]}, ["a"]), ["b"])
        self.assertEqual(route(seq, {"V1-A": ["a", "b"]}, ["a", "b"]), [])
        self.assertEqual(route([], {}), ["finish_dev_panel"])

    def test_residual_is_not_release(self):
        self.assertNotIn("approach_residual_pilot", route([sample(31)], {}))
        self.assertIn("approach_residual_pilot", route([sample(32)], {}))
        self.assertEqual(nominations([sample(32)]), [])

    def test_two_seeds(self):
        a = sample(103)
        b = dict(a, seed=1902, actor_sha="b"*64)
        self.assertEqual(len(nominations([a, b])), 1)
        for patch in ({"seed": 1901, "actor_sha": a["actor_sha"]}, {"actor_sha": a["actor_sha"]},
                      {"family": "other"}, {"panel": "other"}, {"version": "other"}, {"rung": 2}):
            self.assertEqual(nominations([a, dict(b, **patch)]), [])
        self.assertEqual(nominations([sample(102), b]), [])
        weak = deepcopy(a)
        weak["per_task"] = dict(zip(TASKS, [21, 26, 28, 28]))
        self.assertFalse(nominations([weak, b]))

    def test_no_early_exit(self):
        self.assertEqual(run_state(
            ready=0, leases=0, producers=1, unclassified=0), "wait_for_evidence")
        self.assertEqual(run_state(ready=0, leases=1, producers=0, unclassified=0), "wait_for_evidence")
        self.assertEqual(run_state(ready=0, leases=0, producers=0, unclassified=1), "resolve_blocked_dependencies")

    def test_publish_offline_and_stop(self):
        self.assertEqual(run_state(ready=1, leases=0, producers=0, unclassified=0,
                                   publish_pending=True), "dispatch")
        self.assertEqual(run_state(ready=0, leases=0, producers=0, unclassified=0,
                                   publish_pending=True), "science_closed_publish_pending")
        self.assertEqual(run_state(ready=1, leases=1, producers=0, unclassified=0, stop=True), "drain")
        self.assertEqual(run_state(ready=1, leases=0, producers=0, unclassified=0, stop=True), "paused")
