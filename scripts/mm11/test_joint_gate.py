"""Synthetic boundary tests. None of these records are experimental evidence."""
from copy import deepcopy
import unittest
from joint_gate import C, obj_sha, score, interval, read_obj


def fixture(split, numbers, dev=None):
    m = dict(split=split, scope=C["policy_scope"], protocol=C["protocol"], audited=True,
             recipe=obj_sha("recipe"), judge=obj_sha("judge"), data_audit=obj_sha(split),
             packages={str(s):obj_sha(s) for s in C["seeds"]},
             draws={f"{split}/{t}/{i}":t for t in C["tasks"] for i in range(C["per_task"][split])})
    if dev:
        m["dev_score"] = obj_sha(dev)
    records = []
    freeze = obj_sha(m)
    for j, s in enumerate(C["seeds"]):
        for d, t in m["draws"].items():
            passed = int(d.rsplit("/", 1)[1]) < numbers[j][C["tasks"].index(t)]
            records.append(dict(manifest=freeze, seed=s, package=m["packages"][str(s)], draw=d, task=t,
                                events=C["events"] if passed else C["events"][:4], terminal=True,
                                start_tick=0, inherited=0, reset=False, assisted=False, privileged=False,
                                truncated=False, reference_replay=False, trace=obj_sha([s,d]),
                                failure=None if passed else "load", full_from_start=passed))
    return m, records


class Gates(unittest.TestCase):
    def setUp(self):
        self.dev = score(*fixture("dev", [[28,28,30,30]]*3))

    def test_levels(self):
        for a, level in (([[0]*4]*3, "J0"), ([[1]*4]*2+[[0]*4], "J1"), ([[0,8,8,8]]*3, "J0")):
            self.assertEqual(score(*fixture("smoke", a))["level"], level)
        self.assertEqual(self.dev["level"], "J2")
        self.assertEqual(score(*fixture("dev", [[27,32,32,32]]*3))["level"], "J1")

    def test_complete(self):
        for a, level in (([112,121,121,121], "J3"), ([112,120,121,121], "CONFIRM_FAILED"),
                         ([111,128,128,128], "CONFIRM_FAILED")):
            m, rows = fixture("confirm", [[128]*4]*2+[a], self.dev)
            self.assertEqual(score(m, rows, self.dev)["level"], level)
        self.assertGreaterEqual(interval(475,512)[0], .9)
        self.assertLess(interval(474,512)[0], .9)

    def test_reject_episodes(self):
        m, rows = fixture("dev", [[32]*4]*3)
        for key, value in dict(inherited=2, start_tick=1, reset=True, truncated=True, privileged=True,
                               assisted=True, terminal=False, package=obj_sha(7), trace=rows[1]["trace"],
                               full_from_start=False, failure="load", events=["open"], reference_replay=True).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(m, [dict(rows[0], **{key:value})]+rows[1:])
        for data in (rows[:-1], rows+[rows[0]], [rows[1]]+rows[1:]):
            with self.assertRaises(ValueError):
                score(m, data)
        with self.assertRaises(ValueError):
            read_obj('{"test":1,"test":2}')

    def test_lock(self):
        m, rows = fixture("confirm", [[128]*4]*3, self.dev)
        with self.assertRaises(ValueError):
            score(m, rows)
        for key, value in (("level","J1"), ("draws",list(m["draws"])), ("judge",obj_sha("changed"))):
            d = deepcopy(self.dev)
            d[key] = value
            with self.assertRaises(ValueError):
                score(dict(m, dev_score=obj_sha(d)), rows, d)


if __name__ == "__main__":
    unittest.main()
