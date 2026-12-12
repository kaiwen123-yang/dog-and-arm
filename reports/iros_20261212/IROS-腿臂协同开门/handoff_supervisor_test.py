"""Synthetic contract checks only. Run python -B handoff_supervisor_test.py."""
import unittest
from dataclasses import replace

from handoff_supervisor import Load, Observation, Permits, State as S, Supervisor


class Feed:
    """The test assumes exact application of each command, without any dynamics."""

    def __init__(self, sign=-1):
        self.ctrl = Supervisor(closing_sign=sign)
        self.tick = 0
        self.prev = (0., .01) + (0.,)*6 + (.7,)

    def step(self, permits=None, **features):
        k = self.tick
        o = Observation(k, k if k % 5 == 0 else None, True, Load.FREE,
                        2., .1, 0., 0., 50., 77.)
        p = Permits(k, 0, tracking=True, station_ok=True, stowed_clear=True,
                    reach_ok=True, arm=self.prev[2:8])
        old = self.prev
        d = self.ctrl.step(old, replace(o, **features),
                           None if permits is False else replace(p, **(permits or {})))
        self.tick += 1
        self.prev = d.high9
        if d.reason != "approved_approach":
            assert d.high9[:2] == (0., 0.)
        if d.reason not in ("reach", "approved_return_step", "close_only"):
            assert d.high9[2:] == old[2:]
        return d

    def until(self, desired, permits=None, **features):
        for _ in range(70):
            ans = self.step(permits, **features)
            if ans.state is desired:
                return ans
        raise AssertionError((desired, ans))


def reach():
    h = Feed()
    h.until(S.REACH)
    return h


def revoked():
    h = reach()
    h.step(dict(arm=(.02,)*6, stowed_clear=False))
    event = h.step(dict(arm=(-.8,)*6, nav_ok=True, nav=(.07, .08)), target_mm=18.)
    assert event.state is S.REVOKE and event.high9[2:8] == (.02,)*6
    assert h.step().state is S.HOLD
    return h


def closing(sign=-1):
    h = Feed(sign)
    h.until(S.REACH)
    h.until(S.CLOSE, dict(close_ok=True, stowed_clear=False), tcp_mm=3.)
    return h


class HandoffTests(unittest.TestCase):
    def test_wait_for_positive_station_check(self):
        h = Feed()
        for _ in range(80):
            self.assertEqual(h.step(dict(station_ok=None)).state, S.CANDIDATE)
        h.until(S.VERIFY)
        for _ in range(51):
            self.assertEqual(h.step().state, S.VERIFY)
        self.assertEqual(h.until(S.REACH).reason, "station_accepted")

    def test_time_without_enough_images_cannot_pass(self):
        h = Feed()
        h.step()
        for k in range(1, 65):
            self.assertEqual(h.step(image_tick=k if k % 7 == 0 else None).state, S.VERIFY)

    def test_invalid_or_future_image_held_until_new_capture(self):
        for k in (0, 10, -1, True):
            h = Feed()
            h.step()
            self.assertEqual(h.step(image_tick=k).reason, "invalid_or_duplicate_image")
            self.assertEqual(h.step().reason, "stale_image")

    def test_age_and_prediction_only_ticks(self):
        h = Feed()
        h.step()
        for _ in range(7):
            self.assertEqual(h.step(image_tick=None).state, S.VERIFY)
        self.assertEqual(h.step(image_tick=None).reason, "stale_image")

    def test_broken_control_clock_stops(self):
        for k in (0, 2):
            h = Feed()
            h.step()
            self.assertEqual(h.step(tick=k).state, S.STOP)
            self.assertEqual(h.step().state, S.STOP)

    def test_bad_applied_command_stops_instead_of_guessing(self):
        h = Feed()
        h.prev = (0.,)*8 + (float("nan"),)
        with self.assertRaises(ValueError):
            h.step()
        self.assertEqual(h.ctrl.state, S.STOP)

    def test_revoke_on_sensor_and_permit_failures(self):
        for p, features in [(False, {}), (dict(tick=0), {}), (dict(station=4), {}),
                            (dict(tracking=False), {}), (dict(reach_ok=False), {}),
                            (dict(arm=(.03,)*6), {}), (dict(arm=(.01,)*5), {}),
                            (dict(arm=(float("nan"),)*6), {}), ({}, dict(valid=False)),
                            ({}, dict(tcp_mm=float("nan"))), ({}, dict(image_tick=55)),
                            ({}, dict(heading_deg=-1.6)), ({}, dict(speed_mm_s=5.1))]:
            with self.subTest(p=p, features=features):
                self.assertEqual(reach().step(p, **features).state, S.REVOKE)

    def test_no_permit_no_retreat(self):
        for permit, jaw in [(False, 77.), (True, 70.)]:
            h = revoked()
            for _ in range(20):
                d = h.step(dict(stowed_clear=False, retract_ok=permit, arm=(0.,)*6),
                           jaw_mm=jaw)
                self.assertEqual(d.state, S.HOLD)

    def test_path_interruption_holds_last_arm_and_jaw(self):
        h = revoked()
        d = h.until(S.RETRACT, dict(stowed_clear=False, retract_ok=True, arm=(.01,)*6))
        self.assertEqual(d.high9[2:8], (.01,)*6)
        d2 = h.step(dict(stowed_clear=False, retract_ok=False, arm=(0.,)*6))
        self.assertEqual(d2.state, S.REVOKE)
        self.assertEqual(d2.high9, d.high9)

    def test_oversized_return_and_timeout_do_not_unlock(self):
        h = revoked()
        for _ in range(101):
            d = h.step(dict(stowed_clear=False, retract_ok=True, arm=(-.6,)*6))
        self.assertEqual(d.state, S.STOP)
        self.assertEqual(h.step().state, S.STOP)

    def test_repeated_revoke_does_not_reset_timeout(self):
        h = revoked()
        start = h.ctrl.recovery_start
        while h.tick <= start+100:
            d = h.step(dict(stowed_clear=False, retract_ok=h.ctrl.state != S.RETRACT))
        self.assertEqual(d.reason, "recovery_timeout")
        self.assertEqual(d.state, S.STOP)

    def test_remeasurement_requires_new_frame_dwell_and_full_validation(self):
        h = revoked()
        h.until(S.REMEASURE)
        for _ in range(25):
            self.assertEqual(h.step(dict(station_ok=None)).state, S.REMEASURE)
        h.until(S.VERIFY)
        for _ in range(50):
            self.assertEqual(h.step().state, S.VERIFY)
        h.until(S.REACH)

    def test_outside_requires_a_different_station(self):
        h = revoked()
        h.until(S.RETRACT, dict(stowed_clear=False, retract_ok=True, arm=(.01,)*6))
        h.until(S.REMEASURE)
        h.until(S.RESELECT, dict(station_ok=False), target_mm=25.)
        nav = dict(nav_ok=True, nav=(.03, .01))
        for _ in range(10):
            self.assertEqual(h.step(nav).state, S.RESELECT)
        h.until(S.CANDIDATE, dict(station=1))
        self.assertEqual(h.step(dict(nav, station=1), target_mm=25.).high9[:2], nav["nav"])
        for flags in (dict(stowed_clear=False), dict(nav_ok=False), dict(nav=(.5,.1))):
            d = h.step(dict(nav, station=1, **flags), target_mm=25.)
            self.assertEqual(d.high9[:2], (0., 0.))

    def test_closure_direction_and_no_release(self):
        for sign in (-1, 1):
            h = closing(sign)
            d = h.step(dict(close_ok=True, close_delta=.01), tcp_mm=4.)
            self.assertAlmostEqual(d.high9[-1], .7+sign*.01)
            d = h.step(dict(close_ok=True, close_delta=-.01), tcp_mm=4.)
            self.assertEqual(d.state, S.LOAD_UNKNOWN)
            self.assertEqual(d.high9, h.step().high9)

    def test_confirmed_contact_then_lost(self):
        h = closing()
        ok = dict(close_ok=True, close_delta=.01)
        d = h.until(S.LOADED, ok, tcp_mm=3., load=Load.CONFIRMED, jaw_mm=27.)
        self.assertEqual(h.step(ok, load=Load.CONFIRMED, tcp_mm=4., jaw_mm=25.).state,
                         S.LOADED)
        self.assertEqual(h.step(ok, jaw_mm=25.).state, S.LOAD_UNKNOWN)
        self.assertEqual(h.step(dict(retract_ok=True, nav_ok=True)).high9, d.high9)

    def test_unknown_load_latched_during_return_or_closure(self):
        for h in (revoked(), closing()):
            old = h.prev
            self.assertEqual(h.step(load=Load.UNKNOWN).state, S.LOAD_UNKNOWN)
            for _ in range(20):
                self.assertEqual(h.step(dict(retract_ok=True)).high9[2:], old[2:])
                self.assertEqual(h.ctrl.state, S.LOAD_UNKNOWN)

    def test_closing_invalid_input_cannot_trigger_reposition(self):
        for o in (dict(valid=False), dict(tcp_mm=9.), dict(target_mm=16.),
                  dict(load=Load.CONFIRMED, jaw_mm=60., tcp_mm=3.)):
            self.assertEqual(closing().step(dict(close_ok=True), **o).state, S.LOAD_UNKNOWN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
