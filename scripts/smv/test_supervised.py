"""Synthetic regression tests. No test scenarios read from the repository."""
import unittest
from .test_smv import fixture
from .supervised import count
from .paired import digest


def only_bc(split,p):
    m,rows=fixture("full","P",split,(p,0,0))
    m["policies"]={"supervised":m["policies"]["supervised"]}
    for key in ("wm","critic","gradient_audit","manifest"): del m[key]
    m["manifest"]=digest(m)
    return m,[dict(r,manifest=m["manifest"]) for r in rows if r["role"]=="supervised"]


class Independent(unittest.TestCase):
    def test_threshold(self):
        for split,p in (("dev",32),("test",128)):
            for x in (p-1,p):
                self.assertEqual(count(*only_bc(split,x))["J3_counts_only"],x>=p)

    def test_bad_controls(self):
        m,rows=only_bc("dev",60)
        for bad in (rows[:-1],rows+[rows[0]],[dict(rows[0],teacher=True)]+rows[1:]):
            with self.assertRaises(ValueError): count(m,bad)
