"""Synthetic boundary cases only. No robot or policy evaluation."""
import math
import unittest

from .approach import screen, sector_distance


class SectorTest(unittest.TestCase):
    def test_edges_and_arc(self):
        def d(p):
            return sector_distance((0, 0), 1, 0, math.pi / 2, p)
        for p, expected in [((0, 0), 0), ((.43, .52), 0), ((.6, .8), 0),
                            ((1.2, 1.6), 1), ((.5, -.3), .3), ((-.3, .5), .3),
                            ((1.3, -.4), .5), ((-3, -4), 5)]:
            with self.subTest(p=p):
                self.assertAlmostEqual(d(p), expected)

    def test_signed_wrap_and_offset(self):
        for direction in (-1, 1):
            start = direction * math.radians(170)
            sweep = direction * math.radians(20)
            self.assertAlmostEqual(sector_distance((2, 1), 1, start, sweep, (1.1, 1)), 0)
            self.assertGreater(sector_distance((2, 1), 1, start, -sweep, (1.1, 1)), .15)

    def test_stationary_and_full(self):
        self.assertAlmostEqual(sector_distance((0, 0), 2, 0, 0, (1, 1)), 1)
        for angle in (-math.tau, math.tau + 1):
            self.assertAlmostEqual(sector_distance((0, 0), 2, 0, angle, (-3, 0)), 1)
        self.assertAlmostEqual(sector_distance((0, 0), 2, 0, 1.5 * math.pi, (-1, -1)), 0)

    def test_invalid(self):
        for length, angle, point in [(0, 1, (1, 2)), (1, math.inf, (1, 2)),
                                     (1, 0, (math.nan, 0)), (1, 0, (1,))]:
            with self.assertRaises(ValueError):
                sector_distance((0, 0), length, 0, angle, point)


class ApproachTest(unittest.TestCase):
    def setUp(self):
        self.door = dict(source="estimated", hinge=(0, 0), length=1, initial_rad=0,
                         sweep_rad=math.pi / 2, leaf_half_thickness=.02)
        self.stations = [
            dict(id=k, source="estimated", center=(x, 0), radius=.2,
                 audit_source="estimated", audit_sha256="a"*64, reachable=True,
                 approach_clear=True, escape_clear=True, visible=True)
            for k, x in (("tangent", 1.25), ("near", 1.26), ("far", 1.5))]
        self.risk = dict(scope="O", source="estimated", ready=True, calibrated=True,
                         model_sha256="b"*64, calibration_sha256="c"*64,
                         p_failure=dict(tangent=0, near=.1, far=.2))

    def pick(self, **overrides):
        kwargs = dict(scope="O", door=self.door, candidates=self.stations,
                      mode="geometry", margin=.03)
        return screen(**dict(kwargs, **overrides))

    def test_fixed_and_geometry(self):
        result = self.pick()
        self.assertEqual(result["stations"]["tangent"]["rejected_by"], ["sweep"])
        self.assertAlmostEqual(result["stations"]["near"]["gap_m"], .01)
        self.assertEqual(result["selected"], "far")
        self.assertIsNone(self.pick(mode="fixed", fixed_id="tangent")["selected"])
        self.assertEqual(self.pick(mode="fixed", fixed_id="near")["selected"], "near")
        self.assertTrue(result["offline_only"])
        self.assertFalse(result["student_evidence"])

    def test_risk_cannot_override_exclusion(self):
        self.assertEqual(self.pick(mode="risk", risk=self.risk)["selected"], "near")
        self.stations[1]["visible"] = False
        self.assertEqual(self.pick(mode="risk", risk=self.risk)["selected"], "far")
        self.stations[2]["escape_clear"] = False
        self.assertIsNone(self.pick(mode="risk", risk=self.risk)["selected"])

    def test_provenance(self):
        for key in ("source", "audit_source"):
            with self.assertRaises(ValueError):
                self.pick(candidates=[dict(self.stations[1], **{key: "privileged_geometry"})])
        with self.assertRaises(ValueError):
            self.pick(door=dict(self.door, source="privileged_geometry"))
        for scope, source in (("P", "privileged_geometry"), ("O+", "estimated_body")):
            rows = [dict(c, source=source, audit_source=source) for c in self.stations]
            result = self.pick(scope=scope, door=dict(self.door, source=source), candidates=rows)
            self.assertFalse(result["student_evidence"])

    def test_audits_and_bad_inputs(self):
        for key in ("approach_clear", "escape_clear", "visible", "reachable"):
            self.assertIsNone(self.pick(candidates=[dict(self.stations[1], **{key: False})])["selected"])
        for changes in (dict(radius=-1), dict(visible=1), dict(audit_sha256="")):
            with self.assertRaises(ValueError):
                self.pick(candidates=[dict(self.stations[1], **changes)])
        for kwargs in (dict(margin=-.1), dict(candidates=self.stations * 2),
                       dict(candidates=[]), dict(mode="fixed"), dict(risk=self.risk),
                       dict(mode="risk")):
            with self.assertRaises(ValueError):
                self.pick(**kwargs)

    def test_invalid_risk(self):
        for changes in (dict(ready=False), dict(calibrated=False), dict(scope="P"),
                        dict(source="privileged_geometry"), dict(calibration_sha256=""),
                        dict(model_sha256=""), dict(p_failure={}),
                        dict(p_failure=dict(self.risk["p_failure"], near=math.nan)),
                        dict(p_failure=dict(self.risk["p_failure"], near=1.1))):
            with self.assertRaises(ValueError):
                self.pick(mode="risk", risk=dict(self.risk, **changes))


if __name__ == "__main__":
    unittest.main()
