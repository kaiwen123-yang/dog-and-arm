"""Exercise the sealed short plan with an in-memory clock and transport only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from . import air_demo_field as field


class Clock:
    def __init__(self):
        self.now = 10.
    def monotonic(self):
        return self.now
    def sleep(self, duration):
        self.now += duration


class FakeDevice:
    def __init__(self, anchor, clock):
        self.q = anchor.copy()
        self.clock = clock
        self.arm_count = 0
        self.dispatch_times = []
        self.first = self.mode_value = self.hold_note = None
        self.holds = 0
        self.stale_after = self.late_after = self.off_track_after = None
        self.bounds = field.JOINT_RANGES.copy()
        self.gripper_calls = 0

    def limits(self):
        return self.bounds[:,0],self.bounds[:,1],np.full(6,3.)

    def read(self):
        x = self.q.copy()
        if self.arm_count == self.off_track_after:
            x[0] += np.deg2rad(2)
        stale = self.stale_after is not None and self.arm_count >= self.stale_after
        return field.Reading(x,self.clock.now-(.2 if stale else .001),True)

    def mode(self, pct):
        self.mode_value = pct

    def arm(self, q, _):
        if self.first is None: self.first = q.copy()
        self.q[:6] = q
        self.arm_count += 1
        self.dispatch_times.append(self.clock.now)
        if self.arm_count == self.late_after: self.clock.sleep(.030)

    def width(self, w, _):
        assert .015 <= w <= .040
        self.gripper_calls += 1
        self.q[6] = w

    def abort_hold(self, clock):
        field.checked_read(self,clock)
        self.holds += 1


class Guards(unittest.TestCase):
    def setUp(self):
        _, self.anchor, (self.t,self.u) = field.load_release()
        self.clock = Clock()
        self.dev = FakeDevice(self.anchor,self.clock)
        self.trace = []

    def go(self):
        field.execute_stream(self.dev,self.t,self.u,self.anchor,self.trace,clock=self.clock)

    def test_complete_verified_short(self):
        self.go()
        self.assertEqual(self.dev.arm_count,len(self.u))
        self.assertEqual(self.dev.mode_value,5)
        self.assertTrue(np.array_equal(self.dev.first,self.anchor[:6]))
        self.assertTrue(np.array_equal(self.dev.q[:6],self.u[-1,:6]))
        self.assertLess(abs(self.dev.q[6]-self.u[-1,6]),.000001)
        self.assertEqual(len(self.trace),len(self.u))

    def test_changed_start_rejected(self):
        self.dev.q[1] += np.deg2rad(1)
        with self.assertRaisesRegex(RuntimeError,"start"):
            self.go()
        self.assertIsNone(self.dev.mode_value)
        self.assertEqual(self.dev.arm_count,0)

    def test_measured_first_step_acceleration_rejected_before_mode(self):
        self.dev.q[0] += np.deg2rad(.1)
        with self.assertRaisesRegex(ValueError,"velocity or acceleration"):
            self.go()
        self.assertIsNone(self.dev.mode_value)
        self.assertEqual(self.dev.arm_count,0)

    def test_controller_limits_rejected(self):
        self.dev.bounds[1,1] = .001
        with self.assertRaisesRegex(ValueError,"controller"):
            self.go()
        self.assertEqual(self.dev.arm_count,0)

    def test_stale_no_replacement_target(self):
        self.dev.stale_after=12
        with self.assertRaisesRegex(RuntimeError,"stale"):
            self.go()
        self.assertEqual(self.dev.arm_count,12)
        self.assertEqual(self.dev.holds,0)
        self.assertIn("Physical stop",self.dev.hold_note)

    def test_timing_overrun(self):
        self.dev.late_after=12
        with self.assertRaisesRegex(RuntimeError,"deadline|overran"):
            self.go()
        self.assertEqual(self.dev.arm_count,12)
        self.assertEqual(self.dev.holds,1)

    def test_delayed_tick_does_not_compress_the_next_tick(self):
        original = self.clock.sleep
        def delayed(duration):
            original(duration)
            if self.dev.arm_count == 6:
                original(.015)
        self.clock.sleep = delayed
        self.go()
        self.assertGreaterEqual(np.diff(self.dev.dispatch_times).min(),.020-1e-10)

    def test_tracking_fault(self):
        self.dev.off_track_after=5
        with self.assertRaisesRegex(RuntimeError,"tracking"):
            self.go()
        self.assertEqual(self.dev.arm_count,5)
        self.assertEqual(self.dev.holds,1)

    def test_stream_refuses_even_verified_full_series(self):
        with np.load(field.RELEASE/"full/plan.npz",allow_pickle=False) as full:
            with self.assertRaisesRegex(ValueError,"Only the sealed short"):
                field.execute_stream(self.dev,full["time_s"],full["target7"],self.anchor,self.trace,clock=self.clock)
        self.assertIsNone(self.dev.mode_value)
        self.assertEqual(self.dev.arm_count,0)

    def test_digest_rejects_substituted_full_plan(self):
        manifest,_,_=field.load_release()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ["air_field_release.json",*manifest["files"]]:
                copy=root/name
                copy.parent.mkdir(exist_ok=True,parents=True)
                copy.write_bytes((field.RELEASE/name).read_bytes())
            (root/"short/plan.npz").write_bytes((root/"full/plan.npz").read_bytes())
            with mock.patch.object(field,"RELEASE",root):
                with self.assertRaisesRegex(ValueError,"digest mismatch"):
                    field.load_release()

    def test_cancel_stops_targets(self):
        def cancel():
            if self.dev.arm_count>=8: raise InterruptedError("cancel")
        with self.assertRaises(InterruptedError):
            field.execute_stream(self.dev,self.t,self.u,self.anchor,self.trace,clock=self.clock,cancel=cancel)
        self.assertEqual(self.dev.arm_count,8)
        self.assertEqual(self.dev.holds,1)


if __name__ == "__main__":
    unittest.main()
