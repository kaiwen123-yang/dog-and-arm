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

    def test_bounded_contact_direction(self):
        from contact_ik import corridor
        from types import SimpleNamespace
        z=SimpleNamespace(q=np.zeros(31),v=np.zeros(30),j=np.eye(6),limits=np.tile([-.6,.6],(6,1)))
        z.limits[0,1]=.001
        r=corridor(z,np.array([1.,0,0]),np.array([0.,1.,0.]))
        self.assertLessEqual(r.forward,.00101)
        self.assertGreater(r.retract,.01)
        self.assertGreater(r.lateral,.01)
        self.assertLessEqual(r.clip(np.array([.003,0,0]))[0],.00101)
        z.j[0,:]=0
        self.assertEqual(corridor(z,np.array([1.,0,0]),np.array([0.,1.,0.])).forward,0.)

    def test_motion_and_compliance(self):
        from impedance import Admittance,blend
        a=Admittance()
        for _ in range(15):
            a.advance(np.array([-2.,0,0]),np.array([1.,0,0]),.003,True)
        self.assertGreater(a.progress,0)
        before=a.progress
        a.advance(np.zeros(3),np.array([1.,0,0]),.06,True)
        self.assertLess(a.progress,before)
        self.assertGreaterEqual(a.energy,0)
        s=blend(np.array([1.,0,0]),np.array([0.,1.,0.]),.5,np.eye(3)*.4)
        self.assertTrue(np.linalg.eigvalsh(s).min()>=-1e-9 and np.linalg.eigvalsh(s).max()<=1.00001)
        self.assertGreater(s[1,1],s[0,0])

    def test_attention_history_and_batch_isolation(self):
        import torch
        from learning54 import Estimator
        torch.manual_seed(13)
        x=torch.randn(2,12,8,6)
        for kind in ("structured","plain"):
            model=Estimator(kind).eval()
            out=model(x,x)
            self.assertEqual(tuple(out.shape),(2,6))
            x[1]+=100.
            torch.testing.assert_close(out[0],model(x,x)[0])

    def test_joint_action_and_ablation(self):
        from control import Coordinator
        from types import SimpleNamespace
        from pathlib import Path
        hold=SimpleNamespace(pos=np.array([1.6,.3,.85]),q=np.zeros(31),v=np.zeros(30),
            velocity=np.array([-.002,0.,0.]),limits=np.tile([-.4,.4],(6,1)),
            j=np.eye(6),base=np.zeros(3),target="push25",holding=False)
        for name in ("A","D","E","no_ik","fixed_axes","fixed_imp","no_return","nominal"):
            c=Coordinator(name,Path('.'))
            step=lambda ok:c.command(hold,np.array([2.,0.,0.]),np.array([2.,0.,0.]),
                np.zeros((12,8,6)),np.array([.4,.2,.35]),np.eye(3),ok)
            for i in range(55):f,x,p,m=step(True)
            self.assertLess(x[0],0)
            self.assertLessEqual(np.linalg.norm(x),.00201)
            self.assertEqual(m.shape,(14,))
            self.assertEqual(bool(np.any(p)),name!="A")
            for i in range(50):f,x,p,m=step(False)
            self.assertTrue(not np.any(p) and not np.any(x))

    def test_sustained_stall(self):
        from guarded import Demand
        g=Demand()
        for _ in range(110):self.assertEqual(g.next(.022,-1.1,1.2),0)
        for _ in range(7):self.assertEqual(g.next(.004,-2.,2.6),0)
        for _ in range(42):w=g.next(.004,-2.,2.6)
        self.assertGreater(w,.5)
        for _ in range(12):w=g.next(.009,-4.,5.)
        self.assertEqual(w,0)

if __name__=="__main__": unittest.main(verbosity=2)
