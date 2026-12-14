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

    def test_base_acceleration_is_not_external_load(self):
        from sense import dynamics_force
        j=np.c_[np.eye(3),np.zeros((3,3))]
        acc=np.arange(6.)+1.
        # First two coordinates include inertia and actuator torques with no external contact.
        f=dynamics_force(j,acc,np.full(6,2.),np.ones(6),acc+1.-[0.,0.,3.,0.,0.,0.])
        np.testing.assert_allclose(f,[0.,0.,3.],atol=.001)

    def test_repeat_legacy(self):
        import os
        if not os.getenv("CHECK_P6_REPLAY"):self.skipTest("physical replay is a separate D54 job")
        from engine import run,job
        import json
        from pathlib import Path
        old=next(x for x in json.loads(Path("parent/trials.json").read_bytes()) if x['name']=='00-assist-arm')
        r=run(job(0,"assist","arm"),save_trace=False)
        for key in ("digest","failure","steps","door_deg","tcp_mm","peak_N","pass_p6"):
            self.assertEqual(old[key],r[key])

if __name__=="__main__": unittest.main(verbosity=2)
