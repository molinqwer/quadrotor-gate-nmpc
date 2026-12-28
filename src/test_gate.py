import math
from pathlib import Path
import subprocess
import sys
import unittest
from contextlib import closing

import numpy as np

import gate_state
from dynamic_gate import CENTER, Motion, Scene, Course, clearance, state
from airframe import OFFSET
from run_gate import Run, options


class GateTests(unittest.TestCase):
    def test_native_import_order_and_shutdown(self):
        # The parent cannot observe its own native-module teardown.
        for names in ["gate_state, scipy.optimize", "scipy.optimize, gate_state"]:
            subprocess.run([sys.executable, "-B", "-c", f"import {names}"],
                           cwd=Path(__file__).parent, check=True, timeout=30)

    def test_cpp(self):
        np.testing.assert_allclose(gate_state.predict_cv(np.array([-.5, 1.]), .04), [-.46, 1.])
        with self.assertRaises(ValueError):
            gate_state.predict_cv(np.zeros(2), -.04)

    def test_modes(self):
        sine = Motion()
        self.assertAlmostEqual(sine.sample(0)[1], 2*math.pi*.30*.55)
        self.assertAlmostEqual(sine.sample(2500)[0], -1.4)
        self.assertAlmostEqual(sine.sample(2500)[1], 0.)
        self.assertAlmostEqual(Motion("linear").sample(1000)[0], -.35)
        with self.assertRaises(ValueError):
            Motion("linear").sample(1001)
        a, b = Motion("random", 123), Motion("random", 123)
        for k in range(0, 10001, 13):
            self.assertLessEqual(abs(a.sample(k)[0]-CENTER[1]), .600001)
        for k in [1, 99, 1200, 5200, 9999, 500]:
            self.assertEqual(a.sample(k), b.sample(k))
            diff = (a.sample(k+1)[0]-a.sample(k-1)[0])/.002
            self.assertAlmostEqual(diff, a.sample(k)[1], delta=.0001)

    def test_rigid_group_and_reset(self):
        s = Scene(Motion())
        before = s.data.geom_xpos.copy()
        ids = np.flatnonzero(s.model.geom_bodyid == s.model.body("gate2").id)
        self.assertEqual(len(ids), 11)
        for _ in range(1000):
            s.step()
        s.sync_geometry()
        delta = np.zeros_like(before)
        delta[ids, 1] = .55*math.sin(2*math.pi*.30)
        np.testing.assert_allclose(s.data.geom_xpos-before, delta, atol=1e-7)
        self.assertAlmostEqual(s.data.time, 1.)
        s.reset(Motion())
        np.testing.assert_allclose(s.data.geom_xpos, before, atol=1e-9)
        self.assertEqual(s.ms, 0)

    def test_gate_sweeps_into_rotor_after_crossing_plane(self):
        s = Scene(Motion(phase=math.pi/2))
        s.data.qpos[:3] = [6.12, -.30, 1.12] - OFFSET
        s.sync_geometry()
        self.assertEqual(s.data.ncon, 0)
        self.assertGreater(clearance(state(s.data)[:3], s.center), 0.)
        score = Course(s)
        for _ in range(1500):
            s.step()
            score.observe(s)
            if score.contact:
                break
        self.assertIsNotNone(score.contact)
        self.assertIn("post_1_1", score.contact)
        self.assertLess(score.margins[1], 0.)
        self.assertGreater(state(s.data)[0], CENTER[0])
        self.assertFalse(score.clear)

    def test_fixed_reference(self):
        with closing(Run(options(["--fly", "--mode", "static"]))) as run:
            while not run.done:
                run.advance()
            self.assertTrue(run.course.clear)
            self.assertGreater(run.course.margins[1], .35)
            ref = run.ref.copy()
            run.args.mode = "sine"
            run.reset(True)
            np.testing.assert_allclose(run.ref, ref)
            while not run.done:
                run.advance()
            self.assertTrue(run.course.clear)
            self.assertLess(run.course.margins[1], .04)
            self.assertLess(run.course.events[1][2], -.45)
            self.assertEqual(run.scene.ms, 9000)


if __name__ == "__main__":
    unittest.main()
