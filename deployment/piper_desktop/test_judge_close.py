"""Exercise the new initial condition, regrasp ordering and terminal closed-angle checks."""
import unittest

from .judge_close import score
from .test_judge_open import event_trace


def closing_trace():
    trace = event_trace()
    trace["hinge_deg"] = (60. - trace["hinge_deg"]) * (60.037640266859654 / 60.)
    trace["arm_q_rad"][0] = trace["arm_home_rad"]
    return trace


class CloseJudgeTests(unittest.TestCase):
    def test_fresh_regrasp_then_closure(self):
        result = score(closing_trace())
        self.assertTrue(result["success"])
        self.assertEqual(result["final_closed_error_deg"], 0.)
        self.assertEqual([e["phase"] for e in result["events"]], [
            "reach_handle", "grasp", "close", "hold", "release", "retreat_arm",
            "post_release_hold", "stow", "final"])

    def test_opening_motion_does_not_count_as_closing(self):
        result = score(event_trace())
        self.assertEqual(result["failure"]["step"], 0)

    def test_contact_at_start_is_not_a_new_grasp(self):
        trace = closing_trace()
        trace["door_force_sum_n"][0] = 1
        self.assertEqual(score(trace)["failure"]["step"], 0)

    def test_early_closure_remains_a_failure_after_reopening(self):
        trace = closing_trace()
        trace["hinge_deg"][65] = 0.
        result = score(trace)
        self.assertEqual(result["failure"]["reason"], "door_left_registered_opening_before_confirmed_regrasp")
        self.assertEqual(result["failure"]["phase"], "grasp")

    def test_reopening_in_final_tail_is_detected(self):
        trace = closing_trace()
        trace["hinge_deg"][-1] = 2.01
        self.assertEqual(score(trace)["failure"]["phase"], "completed_tail")


if __name__ == "__main__":
    unittest.main()
