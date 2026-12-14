"""Behavioral tests for the development queue. Run only in the isolated D54 root."""
import unittest
import numpy as np

class Protocol(unittest.TestCase):
    def test_same_load_history_then_different_futures(self):
        from experiment import roots, external
        s=roots()[4]
        cut=sum(s[k] for k in ("onset","ramp","duration"))
        for k in range(cut):
            self.assertEqual(external(s,"sustain",k), external(s,"release",k))
        self.assertLess(external(s,"sustain",cut+999),0)
        self.assertEqual(external(s,"release",cut),0)
        self.assertGreater(external(s,"reverse",cut+100),0)
        self.assertEqual(external(s,"sustain",cut+5000),0)

if __name__=="__main__": unittest.main(verbosity=2)
