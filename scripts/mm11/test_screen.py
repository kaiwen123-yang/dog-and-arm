from copy import deepcopy
import unittest
from joint_gate import C, obj_sha
from screen import initial, screen
from test_joint_gate import fixture


class Screen(unittest.TestCase):
    def setUp(self):
        self.cohorts = {}
        for c in C["controls"]:
            m, rows = fixture("smoke", [[1 if c=="routed_hybrid_contact" else 0]*4]*3)
            m.update(condition=c, recipe=obj_sha(c), packages={str(s):obj_sha([c,s]) for s in C["seeds"]})
            for r in rows:
                r.update(manifest=obj_sha(m), package=m["packages"][str(r["seed"])],
                         trace=obj_sha([c,r["trace"]]))
            self.cohorts[c] = dict(manifest=m, records=rows)

    def test_design(self):
        self.assertEqual(initial()["evaluation_count"], 480)
        answer = screen(self.cohorts)
        self.assertEqual(answer["paired"]["2101/all"]["interaction_pp"],12.5)
        self.assertEqual(answer["top_ties"],["routed_hybrid_contact"])

    def test_pairs(self):
        broken = deepcopy(self.cohorts)
        broken["dense"]["manifest"]["data_audit"] = obj_sha("other")
        with self.assertRaises(ValueError):
            screen(broken)
        self.cohorts.pop("dense")
        with self.assertRaises(ValueError):
            screen(self.cohorts)

    def test_zero_full(self):
        for c, payload in self.cohorts.items():
            for r in payload["records"]:
                r.update(events=C["events"][:4 if c=="dense" else 2], full_from_start=False, failure="fail")
        self.assertEqual(screen(self.cohorts)["top_ties"], ["dense"])


if __name__ == "__main__":
    unittest.main()
