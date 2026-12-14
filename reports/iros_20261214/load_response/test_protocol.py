"""D54 CPU protocol invariants. No extra physics."""
from pathlib import Path
from unittest import TestCase,main
import json
import numpy as np
from feedback import Feedback
from scenarios import cases,design,DT,PROFILES,LAWS,torque
from review import source_key
from pilot import stamp

class Protocol(TestCase):
    def test_frozen(self):
        r=json.loads(Path(__file__).with_name("manifest.json").read_bytes())
        self.assertEqual(r["roots"],design())
        self.assertEqual(stamp(),source_key())

    def test_budget(self):
        x=json.loads(Path(__file__).with_name("direction.json").read_bytes())
        self.assertEqual(sum(x['iros']['work_points'].values()),80)
        self.assertEqual(sum(x['long_term']['work_points'].values()),20)

    def test_cartesian(self):
        slots=cases()
        self.assertEqual(len(slots),128)
        self.assertEqual(len(set((r['env']['slot'],r['profile'],r['law']) for r in slots)),128)
        self.assertEqual(len({r['env']['blind_sensor_seed'] for r in slots}),8)
        for e in design():
            self.assertEqual(sum(r['env']==e for r in slots),len(PROFILES)*len(LAWS))

    def test_shift(self):
        for e in design():
            if e['split']=="inner":
                self.assertTrue(.72<=e['mass_scale']<=1.30 and e['delay']<=1)
            else:
                self.assertTrue((e['mass_scale']<=.65 or e['mass_scale']>=1.6) and e['delay']>=2)
            self.assertTrue(e['friction_Nm']>0 and e['damping_Nms']>0 and e['finger_mu']>0)

    def test_physics_sign_and_prefix(self):
        self.assertEqual(DT,.002)
        for e in design():
            off=sum(e[k] for k in ('onset','ramp','duration'))
            for k in range(off):
                self.assertEqual(torque(e,"resist",k),torque(e,"release",k))
                self.assertEqual(torque(e,"release",k),-torque(e,"assist",k))
                self.assertEqual(torque(e,"quiet",k),0)
            self.assertEqual(torque(e,"release",off-1),-e['torque_Nm'])
            self.assertEqual(torque(e,"release",off),0.)
            self.assertLess(torque(e,"resist",off),0.)
            self.assertEqual(torque(e,"resist",off+e["slow_fall"]),0.)

    def test_feedback_isolation_and_rate(self):
        for mode in LAWS:
            f=Feedback(mode)
            for obs in [np.array([4.,3.,2.])]*50+[np.array([-3.,1.,-2.])]*50:
                prev=f.pose.copy();p=f.shift.copy()
                f.advance(obs,True,np.array([.6,-.3,.4]),np.eye(3))
                self.assertTrue(np.all(np.abs(f.pose-prev)<=np.array([.00013,.00016,.00016])+1.e-10))
                self.assertLessEqual(np.max(np.abs(f.shift-p)),.00008501)
                if mode in ('p6','arm'):self.assertTrue(np.all(f.pose==0))
                if mode in ('p6','body'):self.assertTrue(np.all(f.shift==0))
            for _ in range(60):f.advance(np.zeros(3),False,np.zeros(3),np.eye(3))
            self.assertTrue(np.all(f.pose==0) and np.all(f.shift==0))

    def test_history_order(self):
        h=np.random.default_rng(102).standard_normal((64,3))
        def f(x):
            out=Feedback("both");ys=[]
            for v in x:
                out.advance(v,True,np.array([.6,-.3,.4]),np.eye(3))
                ys.append(np.r_[out.pose,out.shift])
            return np.array(ys)
        y=f(h)
        h[30:]+=10
        np.testing.assert_array_equal(y[:30],f(h)[:30])
        self.assertFalse(np.array_equal(y[30:],f(h)[30:]))

if __name__=="__main__":main()

