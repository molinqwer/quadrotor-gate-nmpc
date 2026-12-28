import unittest
from contextlib import closing

import numpy as np

from run_gate import Run, options, state
from gate_run import FINISH, POINTS, schedule, spline
from timing_plan import DECIDE_MS, HOLD_MS, SHIFTS, clock, retimed


class TimingTests(unittest.TestCase):
    def test_retiming_is_forward_and_preserves_nodes(self):
        times = schedule()
        base = spline(times)
        t = np.arange(0, 8001)*.001
        seam = np.array([DECIDE_MS*.001, times[2], FINISH])
        for shift in SHIFTS:
            with self.subTest(shift=shift):
                phase, rate, _ = clock(t, times[1], shift, times[2])
                self.assertGreaterEqual(rate.min(), -1e-10)
                self.assertGreaterEqual(np.diff(phase).min(), -1e-10)
                path = retimed(base, times[1], shift, times[2])
                for d in range(3):
                    np.testing.assert_allclose(path(seam, d), base(seam, d), atol=1e-9)
                gates = times.copy()
                gates[1] += shift*.001
                np.testing.assert_allclose(path(gates, 0), POINTS[1:4], atol=1e-9)
                if shift == HOLD_MS:
                    np.testing.assert_allclose(rate[3300:3401], 0., atol=1e-10)
                # Velocity and acceleration must account for both clock derivatives.
                for d in (0, 1):
                    derivative = np.gradient(path(t, d), .001, axis=0)
                    np.testing.assert_allclose(derivative[1:-1], path(t, d+1)[1:-1], atol=.001)

    def test_stale_or_bad_tracking_keeps_schedule(self):
        with closing(Run(options(["--fly", "--timing", "--drop", "1"]))) as r:
            original = r.ref.copy()
            while r.scene.ms <= DECIDE_MS:
                r.advance()
            self.assertEqual(r.timing.reason, "stale")
            np.testing.assert_array_equal(original, r.ref)
            r.reset(True)
            r.plan.samples.append((DECIDE_MS, r.plan.nominal))
            self.assertIs(r.timing.choose(DECIDE_MS, r.plan, np.zeros(13)), r.plan)
            self.assertEqual(r.timing.reason, "tracking error")

    def test_automatic_choices_and_reset(self):
        with closing(Run(options(["--fly", "--timing", "--hz", ".6"]))) as r:
            for phase, choice in [(202.5, "early"), (230, "hold"), (247.5, "later"), (112.5, "keep")]:
                with self.subTest(phase=phase):
                    r.args.phase = phase
                    r.reset(True)
                    self.assertEqual(r.timing.reason, "pending")
                    ref = r.ref.copy()
                    speeds = []
                    while not r.done:
                        r.advance()
                        if 3300 <= r.scene.ms <= 3400:
                            speeds.append(np.linalg.norm(state(r.scene.data)[3:6]))
                    self.assertEqual(r.timing.reason, choice)
                    self.assertEqual(len(r.timing.scores), len(SHIFTS))
                    self.assertTrue(r.course.clear)
                    self.assertIn("G2 target", r.sensor_text())
                    np.testing.assert_array_equal(r.ref[:DECIDE_MS], ref[:DECIDE_MS])
                    np.testing.assert_array_equal(r.ref[8000:], ref[8000:])
                    self.assertAlmostEqual(r.course.events[1][1], r.plan.gate_ms*.001, delta=.012)
                    self.assertLess(np.linalg.norm(state(r.scene.data)[:3]-POINTS[-1]), .05)
                    if choice == "hold":
                        self.assertLess(min(speeds), .05)
                    with self.assertRaises(ValueError):
                        r.timing.choose(DECIDE_MS, r.plan, state(r.scene.data))

    def test_irregular_motion_retains_online_lateral_planner(self):
        with closing(Run(options(["--fly", "--timing", "--mode", "random", "--seed", "305"]))) as r:
            while not r.done:
                r.advance()
            self.assertEqual(r.timing.reason, "no verified period")
            self.assertEqual(r.timing.shift_ms, 0)
            self.assertGreater(len(r.plan.history), 0)
            self.assertTrue(r.course.clear)

    def test_comparison_restart(self):
        args = options(["--timing", "--fly", "--hz", ".6", "--phase", "247.5", "--seed", "505"])
        with closing(Run(args)) as run:
            events = []
            for timing in (True, False, True):
                if events:
                    run.toggle_timing()
                self.assertEqual(run.scene.ms, 0)
                self.assertEqual(run.timing is not None, timing)
                while not run.done:
                    run.advance()
                events.append(run.course.events.copy())
                self.assertIn("G2 min margin", run.sensor_text())
                self.assertEqual(run.plan.gate_ms, 4160 if timing else 3860)
                self.assertTrue(run.plan.history)
            np.testing.assert_allclose(events[0], events[2], atol=1e-8)
            self.assertGreater(events[0][1][1] - events[1][1][1], .29)


if __name__ == "__main__":
    unittest.main()
