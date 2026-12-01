"""Exercise event ordering and failure boundaries without claiming simulated task success."""
import unittest

import numpy as np

from .judge_open import score


def event_trace():
    counts = [1, 30, 100, 75, 250, 75, 75, 1500, 75, 1500, 3]
    p = np.repeat(np.arange(len(counts)), counts)
    n = len(p)
    bilateral = (p >= 2) & (p <= 4)
    q = np.zeros((n,6))
    q[p < 8, 0] = .2
    return dict(time_s=np.arange(n)*.002, dt_s=.002, hinge_deg=np.where(p>=3,60.,0.),
                hinge_velocity_rad_s=np.zeros(n), width_m=np.where(bilateral,.024,.09),
                tcp_handle_m=np.where((p>=1)&(p<=5),.001,.11), arm_q_rad=q, arm_qvel_rad_s=np.zeros_like(q),
                arm_home_rad=np.zeros(6), finger_normal_n=np.broadcast_to(bilateral[:,None],(n,2)).astype(float).copy(),
                net_door_n=np.zeros(n), door_force_sum_n=2*bilateral, unexpected_normal_n=np.zeros(n),
                unexpected_pair=np.zeros((n,2),int), geom_names=np.array(["finger","table"]),
                actuator_force=np.zeros((n,7)), actuator_limits=np.tile([-10,10],(7,1)), arm_margin_rad=np.ones(n),
                solver_warnings=np.zeros(n), finite_post_state=np.ones(n,bool))


class JudgeTests(unittest.TestCase):
    def test_ordered_minimum_dwell(self):
        result = score(event_trace())
        self.assertTrue(result["success"])
        self.assertEqual([round(e["continuous_s"],3) for e in result["events"]],
                         [.06,.2,.15,.5,.15,.15,3.,.15,3.])

    def test_single_finger_cannot_grasp(self):
        a=event_trace()
        a["finger_normal_n"][:,0] = 0
        result = score(a)
        self.assertFalse(result["success"])
        self.assertEqual([e["phase"] for e in result["events"]], ["reach_handle"])

    def test_grasp_dwell_cannot_accumulate_across_gap(self):
        a=event_trace()
        a["finger_normal_n"][77,1] = 0
        self.assertEqual(score(a)["failure"]["phase"], "grasp")

    def test_collision_after_completion_is_not_hidden(self):
        a=event_trace()
        a["unexpected_normal_n"][-1] = .1
        a["unexpected_pair"][-1] = [0,1]
        failure=score(a)["failure"]
        self.assertEqual(failure["reason"], "unexpected_contact:finger,table")
        self.assertEqual(failure["phase"], "completed_tail")

    def test_renewed_contact_after_confirmed_release(self):
        a=event_trace()
        a["door_force_sum_n"][600] = 1
        self.assertEqual(score(a)["failure"]["reason"], "renewed_door_contact_after_release")

    def test_out_of_bounds_net_load_cannot_pass(self):
        a=event_trace()
        a["net_door_n"][150] = 6.001
        self.assertEqual(score(a)["failure"]["phase"], "open")

    def test_stow_without_stop_fails(self):
        a=event_trace()
        a["arm_qvel_rad_s"][:,2]=.051
        self.assertEqual(score(a)["failure"]["phase"], "final")

    def test_gap_is_not_interpreted_as_held_intervals(self):
        a=event_trace()
        a["time_s"][400:] += .002
        with self.assertRaisesRegex(ValueError,"uninterrupted"):
            score(a)


if __name__ == "__main__":
    unittest.main()
