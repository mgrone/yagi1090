import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FAKE = os.path.join(ROOT, "tests", "fake_nec2pp.py")
EX = os.path.join(ROOT, "examples")

from yagiopt import blueprint, necio, report  # noqa: E402
from yagiopt.config import ConfigError, load_config, validate  # noqa: E402
from yagiopt.elements import Segmenter, build_model  # noqa: E402
from yagiopt.objective import Objective, model_from_cfg  # noqa: E402


def _expected_sweep_points(cfg):
    c = report.control_from(cfg)
    return necio.freq_plan(c.sweep_start_mhz, c.sweep_stop_mhz, c.sweep_step_mhz)[0]


class Geometry(unittest.TestCase):
    def test_example_builds_with_one_feed_and_unique_tags(self):
        cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))
        m = model_from_cfg(cfg)
        tags = [w.tag for w in m.wires]
        self.assertEqual(tags, list(range(1, len(tags) + 1)))
        driven = [e for e in m.elements if e.id == "driven"][0]
        self.assertTrue(driven.first_tag <= m.feed_tag <= driven.last_tag)
        self.assertEqual(m.feed_tag, driven.first_tag + 3)   # left side of the folded dipole
        self.assertEqual(sum(e.is_feed for e in m.elements), 1)
        self.assertTrue(all(w.segs % 2 == 1 for w in m.wires))

    def test_x_after_orders_elements(self):
        cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))
        xs = [e.x_m for e in model_from_cfg(cfg).elements]
        self.assertEqual(xs, sorted(xs))
        self.assertAlmostEqual(xs[1], 0.055)

    def test_all_shapes_build_and_close_up(self):
        cfg = load_config(os.path.join(EX, "shapes_demo.yaml"))
        m = model_from_cfg(cfg)
        self.assertEqual(len(m.elements), 5)      # screen, driven, d1, d2, grid
        loop = [e for e in m.elements if e.id == "driven"][0]
        ws = loop.built.wires
        for a, b in zip(ws, ws[1:] + ws[:1]):  # polygon is closed, ends coincide
            self.assertEqual(a.p2, b.p1)

    def test_frozen_segmentation_keeps_counts(self):
        cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))
        seg = Segmenter()
        a = build_model(cfg["model"], seg)
        cfg["model"][0]["length_cm"] = 20.0
        b = build_model(cfg["model"], seg)
        self.assertEqual([w.segs for w in a.wires][:1], [w.segs for w in b.wires][:1])

    def test_validation_reports_problems(self):
        cfg = {"model": [{"id": "a", "type": "nope", "x_pos_cm": 0}]}
        with self.assertRaises(ConfigError) as cm:
            validate(cfg)
        self.assertIn("unknown type", str(cm.exception))
        self.assertIn("is_feed", str(cm.exception))


class Parser(unittest.TestCase):
    SAMPLE = """
      FREQUENCY :  1.0900E+03 MHZ
                       - - - ANTENNA INPUT PARAMETERS - - -
  TAG   SEG       VOLTAGE (VOLTS)         CURRENT (AMPS)         IMPEDANCE (OHMS)
  NO.   NO.     REAL      IMAGINARY     REAL      IMAGINARY     REAL      IMAGINARY
    2     1  1.0000E+00  0.0000E+00  1.0000E-02 -1.0000E-03  4.9000E+01 -3.5000E+00  1.0E-02 1.0E-03  5.0E-03

                       - - - RADIATION PATTERNS - - -

  THETA     PHI      VERT.    HOR.    TOTAL
 DEGREES   DEGREES     DB       DB       DB
    90.00     0.00   -50.00     7.10     7.10  0.0 0.0 LINEAR
    90.00   180.00   -50.00    -4.00    -4.00  0.0 0.0 LINEAR

  AVERAGE POWER GAIN: 1.0
"""

    def test_parse(self):
        r = necio.parse_output(self.SAMPLE)
        self.assertEqual(len(r), 1)
        self.assertAlmostEqual(r[0].freq_mhz, 1090.0)
        self.assertAlmostEqual(r[0].z.real, 49.0)
        self.assertAlmostEqual(r[0].z.imag, -3.5)
        self.assertAlmostEqual(r[0].pattern.gain_at(90, 0), 7.1)
        self.assertAlmostEqual(r[0].pattern.gain_at(90, 180), -4.0)

    def test_swr(self):
        self.assertAlmostEqual(necio.swr(50 + 0j), 1.0)
        self.assertAlmostEqual(necio.swr(100 + 0j), 2.0)


class WithFakeNec(unittest.TestCase):
    def test_objective_and_report(self):
        cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))
        obj = Objective(cfg, FAKE)
        ev = obj.evaluate(obj.defaults(), strict=True)
        self.assertIsNotNone(ev.gain_dbi)
        self.assertGreater(len(obj.seg.plan), 0)
        with tempfile.TemporaryDirectory() as td:
            info = report.run_report(cfg, td, FAKE, simulate=True)
            for f in ("blueprint.pdf", "pattern.png", "frequency_response.png",
                      "cutlist.csv", "sweep.csv", "model.nec"):
                self.assertTrue(os.path.getsize(os.path.join(td, f)) > 0, f)

    def test_blueprint_without_nec(self):
        cfg = load_config(os.path.join(EX, "shapes_demo.yaml"))
        with tempfile.TemporaryDirectory() as td:
            info = report.run_report(cfg, td, "does-not-exist", simulate=False)
            self.assertTrue(os.path.getsize(os.path.join(td, "blueprint.pdf")) > 0)

    def test_missing_executable_is_loud(self):
        cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))
        obj = Objective(cfg, "does-not-exist")
        with self.assertRaises(necio.NecNotFound):
            obj.evaluate(obj.defaults())


class NewShapes(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(os.path.join(EX, "shapes_3d.yaml"))
        self.m = model_from_cfg(self.cfg)

    def test_vee_gap_key_does_not_clash_with_boom_spacing(self):
        v = self.m.elements[1]
        self.assertAlmostEqual(v.x_m, 0.04)          # gap_cm = boom spacing
        self.assertEqual(len(v.built.wires), 2)      # not fed -> arms meet, no feed wire

    def test_fed_vee_has_a_feed_gap_wire(self):
        self.assertEqual(len(self.m.elements[0].built.wires), 3)
        self.assertEqual(self.m.feed_tag, 1)

    def test_horn_flares_and_bends_along_boom(self):
        h = self.m.elements[2].built.wires
        xs = [q[0] for w in h for q in (w.p1, w.p2)]
        self.assertAlmostEqual(max(xs) - min(xs), 0.05, places=6)
        top = max(q[2] for w in h for q in (w.p1, w.p2))
        self.assertAlmostEqual(top, 0.0025 + 0.04, places=6)

    def test_blueprint_for_3d_shapes(self):
        with tempfile.TemporaryDirectory() as td:
            report.run_report(self.cfg, td, "none", simulate=False)
            self.assertTrue(os.path.getsize(os.path.join(td, "blueprint.pdf")) > 0)
            with open(os.path.join(td, "cutlist.csv")) as fh:
                self.assertIn("side", fh.read())


class SweepFallback(unittest.TestCase):
    def test_sweep_survives_unsplit_output(self):
        os.environ["FAKE_NEC_SINGLE"] = "1"
        try:
            cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))
            with tempfile.TemporaryDirectory() as td:
                info = report.run_report(cfg, td, FAKE, simulate=True)
                rows = open(os.path.join(td, "sweep.csv")).read().strip().splitlines()
                self.assertEqual(len(rows) - 1, _expected_sweep_points(cfg))
                self.assertTrue(any("one frequency at a time" in w for w in info["warnings"]))
                self.assertTrue(os.path.getsize(os.path.join(td, "frequency_response.png")) > 0)
        finally:
            del os.environ["FAKE_NEC_SINGLE"]


class Vee(unittest.TestCase):
    def _build(self, **kw):
        el = {"id": "v", "type": "vee", "arm_length_cm": 6.0, "x_pos_cm": 0.0}
        el.update(kw)
        return build_model([el, {"id": "f", "type": "rod", "length_cm": 10, "x_pos_cm": 5,
                                 "is_feed": True}], Segmenter()).elements[0].built.wires

    def test_vee_over_180_flips_direction(self):
        a = self._build(angle_deg=220)                      # = 140 backward
        b = self._build(angle_deg=140, direction="backward")
        for wa, wb in zip(a, b):
            self.assertEqual(wa.p2, wb.p2)
        fwd = self._build(angle_deg=140)
        self.assertGreater(fwd[0].p2[0], 0)                 # forward tips at +x
        self.assertLess(a[0].p2[0], 0)                      # 220 forward -> tips at -x

    def test_vee_180_is_straight_and_limits(self):
        w = self._build(angle_deg=180)
        self.assertAlmostEqual(w[0].p2[0], 0.0, places=9)
        with self.assertRaises(Exception):
            self._build(angle_deg=355)




class Moxon(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(os.path.join(EX, "moxon_yagi.yaml"))
        self.m = model_from_cfg(self.cfg)

    def test_shape_tails_and_feed(self):
        d = self.m.elements[1]
        straight, t1, t2 = d.built.wires
        self.assertAlmostEqual(straight.length, 0.104, places=6)
        self.assertAlmostEqual(t1.length, 0.023, places=6)
        self.assertLess(t1.p2[0], t1.p1[0])                  # driven tails point backward
        self.assertGreater(self.m.elements[0].built.wires[1].p2[0], 0.0)   # reflector forward
        self.assertEqual(t1.p1, straight.p2)                 # tails are connected to the ends
        self.assertEqual(t2.p1, straight.p1)
        self.assertEqual(self.m.feed_tag, d.first_tag)       # source on the straight section

    def test_tip_gap_is_exact_whatever_the_tails(self):
        from yagiopt.config import apply_values
        for tail_r, tail_d in ((2.5, 2.3), (3.3, 1.7)):
            cfg = apply_values(self.cfg, {"reflector.tail_cm": tail_r, "driven.tail_cm": tail_d,
                                          "driven.tip_gap_cm": 0.8})
            m = model_from_cfg(cfg)
            tip_r = max(q[0] for w in m.elements[0].built.wires for q in (w.p1, w.p2))
            tip_d = min(q[0] for w in m.elements[1].built.wires for q in (w.p1, w.p2))
            self.assertAlmostEqual((tip_d - tip_r) * 1000.0, 8.0, places=6)

    def test_dimension_sheet_reports_tip_gap(self):
        bp = report.blueprint_from(self.cfg)
        text = "\n".join("\n".join(b) for b in blueprint.dimension_blocks(self.m, bp))
        self.assertIn("tail-tip gap to reflector: 5.0 mm", text)
        with tempfile.TemporaryDirectory() as td:
            report.run_report(self.cfg, td, "none", simulate=False)
            self.assertTrue(os.path.getsize(os.path.join(td, "blueprint.pdf")) > 0)


class PyNecBackend(unittest.TestCase):
    FAKEDIR = os.path.join(ROOT, "tests", "fakepynec")

    def setUp(self):
        from yagiopt import pynec_backend
        self.pb = pynec_backend
        sys.path.insert(0, self.FAKEDIR)
        sys.modules.pop("PyNEC", None)
        self.pb._MOD = None
        necio._MODEL_CACHE.clear()      # results are cached by deck text; the fake's env switches
        necio._CACHE.clear()            # are not part of that key
        self.cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))

    def tearDown(self):
        sys.path.remove(self.FAKEDIR)
        sys.modules.pop("PyNEC", None)
        self.pb._MOD = None
        os.environ.pop("FAKE_PYNEC_TRANSPOSE", None)
        os.environ.pop("FAKE_PYNEC_FLAT_SLOW", None)
        necio._MODEL_CACHE.clear()

    def test_auto_picks_pynec_when_importable(self):
        self.assertEqual(necio.resolve_backend("auto"), "pynec")
        self.assertEqual(necio.resolve_backend("cli"), "cli")

    def test_same_cost_as_cli(self):
        a = Objective(self.cfg, FAKE, "cli")
        b = Objective(self.cfg, FAKE, "pynec")
        ea, eb = a.evaluate(a.defaults()), b.evaluate(b.defaults())
        self.assertAlmostEqual(ea.gain_dbi, eb.gain_dbi, places=1)
        self.assertAlmostEqual(ea.swr, eb.swr, places=2)
        self.assertAlmostEqual(ea.fb_db, eb.fb_db, places=1)

    def test_transposed_gain_array_is_handled(self):
        os.environ["FAKE_PYNEC_TRANSPOSE"] = "1"
        b = Objective(self.cfg, FAKE, "pynec")
        a = Objective(self.cfg, FAKE, "cli")
        self.assertAlmostEqual(a.evaluate(a.defaults()).gain_dbi,
                               b.evaluate(b.defaults()).gain_dbi, places=1)

    def test_report_runs_on_pynec(self):
        with tempfile.TemporaryDirectory() as td:
            info = report.run_report(self.cfg, td, FAKE, simulate=True, backend="pynec")
            self.assertEqual(info["backend"], "pynec")
            self.assertTrue(os.path.getsize(os.path.join(td, "frequency_response.png")) > 0)
            with open(os.path.join(td, "sweep.csv")) as fh:
                self.assertEqual(len(fh.read().strip().splitlines()) - 1, _expected_sweep_points(self.cfg))

    def test_compare_command(self):
        from yagiopt import cli
        self.assertEqual(cli.compare_backends(self.cfg, FAKE), 0)

    def test_full_pattern_boresight_with_flat_theta_fastest_array(self):
        # regression: boresight (90, 0) was read from the wrong place in the full 37x73 pattern
        m = model_from_cfg(self.cfg)
        ctl = report.control_from(self.cfg)
        a = necio.simulate_model(m, ctl, necio.RP_FULL, 1090.0, exe=FAKE, backend="cli")
        b = necio.simulate_model(m, ctl, necio.RP_FULL, 1090.0, exe=FAKE, backend="pynec")
        self.assertAlmostEqual(a.freqs[0].pattern.gain_at(90, 0),
                               b.freqs[0].pattern.gain_at(90, 0), places=1)

    def test_compare_detects_a_scrambled_pattern(self):
        from yagiopt import cli
        os.environ["FAKE_PYNEC_FLAT_SLOW"] = "1"
        self.assertEqual(cli.compare_backends(self.cfg, FAKE), 4)


class PyNecMissing(unittest.TestCase):
    def test_auto_falls_back_and_explicit_pynec_fails_loudly(self):
        from yagiopt import pynec_backend
        sys.modules.pop("PyNEC", None)
        pynec_backend._MOD = None
        self.assertEqual(necio.resolve_backend("auto"), "cli")
        with self.assertRaises(necio.NecNotFound):
            necio.resolve_backend("pynec")


class Anchors(unittest.TestCase):
    """Placement with at: <id>.<anchor>, 3-D polyline points, indexed optimisation names."""
    ELS = [
        {"id": "driven", "type": "rod", "length_cm": 12.0, "x_pos_cm": 0.0, "is_feed": True},
        {"id": "tip", "type": "polyline", "at": "driven.top",
         "points_cm": [[0, 0, 0], [1.0, 0, 1.5], [2.0, 0, 1.5]]},
    ]

    def test_polyline_is_attached_exactly_at_the_anchor(self):
        m = build_model(self.ELS, Segmenter())
        rod, tip = m.elements[0].built.wires[0], m.elements[1].built.wires
        self.assertEqual(tip[0].p1, rod.p2)          # same floats: a true junction

    def test_polyline_accepts_3d_points(self):
        m = build_model(self.ELS, Segmenter())
        xs = [q[0] for w in m.elements[1].built.wires for q in (w.p1, w.p2)]
        self.assertAlmostEqual(max(xs) - min(xs), 0.020, places=6)

    def test_optimizing_a_polyline_coordinate(self):
        from yagiopt.config import apply_values
        cfg = {"model": self.ELS,
               "optimize": [{"name": "tip.points_cm.1.2", "lo": 0.5, "hi": 3.0}]}
        cfg2 = apply_values(cfg, {"tip.points_cm.1.2": 2.5})
        top = max(q[2] for w in model_from_cfg(cfg2).elements[1].built.wires for q in (w.p1, w.p2))
        self.assertAlmostEqual(top, 0.06 + 0.025, places=6)

    def test_placement_rules(self):
        bad = {"model": [{"id": "a", "type": "rod", "length_cm": 5, "is_feed": True},
                         {"id": "b", "type": "rod", "length_cm": 5}]}
        with self.assertRaises(ConfigError) as cm:
            validate(bad)
        self.assertIn("only the first element may omit", str(cm.exception))
        with self.assertRaises(ConfigError):
            validate({"model": [{"id": "a", "type": "rod", "length_cm": 5, "is_feed": True},
                                {"id": "b", "type": "rod", "length_cm": 5, "at": "zzz.top"}]})
        with self.assertRaises(Exception) as cm2:
            build_model([{"id": "a", "type": "rod", "length_cm": 5, "is_feed": True},
                         {"id": "b", "type": "rod", "length_cm": 5, "at": "a.nothing"}],
                        Segmenter())
        self.assertIn("no anchor", str(cm2.exception))

    def test_direction_objective_with_other_theta(self):
        from yagiopt.objective import pattern_rp
        cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))
        cfg["objective"] = {"theta_deg": 60, "phi_deg": 0}
        obj = Objective(cfg, FAKE, "cli")
        rp = pattern_rp(obj.settings)
        self.assertEqual((rp.n_theta, rp.n_phi, rp.d_theta), (2, 2, 60.0))
        self.assertIsNotNone(obj.evaluate(obj.defaults(), strict=True).fb_db)

    def test_omni_modes_are_gone(self):
        with self.assertRaises(ConfigError):
            validate({"model": [{"id": "a", "type": "rod", "length_cm": 5, "is_feed": True}],
                      "objective": {"mode": "horizon"}})
        for gone in ("ground_plane", "radials", "ladder"):
            with self.assertRaises(ConfigError):
                validate({"model": [{"id": "a", "type": gone, "is_feed": True}]})


class BlueprintScale(unittest.TestCase):
    def _info(self, name, **bp_over):
        cfg = load_config(os.path.join(EX, name))
        cfg.setdefault("blueprint", {}).update(bp_over)
        m = model_from_cfg(cfg)
        with tempfile.TemporaryDirectory() as td:
            page, warns, scales = blueprint.write_blueprint(
                m, report.control_from(cfg), report.blueprint_from(cfg),
                os.path.join(td, "b.pdf"))
            self.assertGreater(os.path.getsize(os.path.join(td, "b.pdf")), 0)
        return page, warns, scales

    def test_1090_yagi_is_true_size_in_mm(self):
        page, warns, sc = self._info("yagi4_rods.yaml")
        self.assertEqual((page, sc["overview"], sc["elements"], sc["units"]), ("A4", 1.0, 1.0, "mm"))
        self.assertEqual(warns, [])

    def test_20m_yagi_gets_a_reduced_scale_and_cm(self):
        page, warns, sc = self._info("yagi_20m.yaml")
        self.assertEqual(sc["overview"], 0.01)
        self.assertEqual(sc["units"], "cm")
        self.assertEqual(warns, [])

    def test_only_standard_scales_are_used(self):
        allowed = {1.0 / d for d in blueprint.SCALE_DENOMS}
        for name in ("yagi4_rods.yaml", "yagi_20m.yaml", "moxon_yagi.yaml", "shapes_3d.yaml"):
            _, _, sc = self._info(name)
            self.assertIn(sc["overview"], allowed)
            self.assertIn(sc["elements"], allowed)

    def test_scale_can_be_forced_and_units_chosen(self):
        _, _, sc = self._info("yagi4_rods.yaml", scale="1:2", units="cm")
        self.assertEqual((sc["overview"], sc["elements"], sc["units"]), (0.5, 0.5, "cm"))

    def test_elements_can_stay_larger_than_the_overview(self):
        # a long boom forces a small overview scale while each element still fits 1:1
        cfg = load_config(os.path.join(EX, "yagi4_rods.yaml"))
        cfg["model"][3]["gap_cm"] = 60.0
        m = model_from_cfg(cfg)
        with tempfile.TemporaryDirectory() as td:
            _, _, sc = blueprint.write_blueprint(m, report.control_from(cfg),
                                                 report.blueprint_from(cfg),
                                                 os.path.join(td, "b.pdf"))
        self.assertLess(sc["overview"], 1.0)
        self.assertEqual(sc["elements"], 1.0)

    def test_invalid_scale_is_rejected(self):
        with self.assertRaises(ConfigError):
            validate({"model": [{"id": "a", "type": "rod", "length_cm": 5, "is_feed": True}],
                      "blueprint": {"scale": "2:1"}})

    def test_numbers_are_real_sizes_on_reduced_pages(self):
        cfg = load_config(os.path.join(EX, "yagi_20m.yaml"))
        m = model_from_cfg(cfg)
        text = "\n".join("\n".join(b) for b in blueprint.dimension_blocks(
            m, report.blueprint_from(cfg), blueprint.Units("cm")))
        self.assertIn("length          1040.0 cm", text)


if __name__ == "__main__":
    unittest.main()
