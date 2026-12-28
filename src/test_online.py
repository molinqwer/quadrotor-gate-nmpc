from contextlib import closing
import unittest

import numpy as np

from run_gate import Run, options, state
from gate_run import POINTS, FINISH, schedule, spline, table
from online_plan import OnlinePlan, periodic_forecast
from sensing import Tracker, Packet


class OnlineTests(unittest.TestCase):
    def test_periodic_prediction_and_rejection(self):
        t = np.arange(100, 3100, 100)
        y = .55*np.sin(.6*2*np.pi*t/1000+.24)
        future = np.array([3610, 3860, 4110])
        actual = periodic_forecast(list(zip(t, y)), future)
        np.testing.assert_allclose(actual, .55*np.sin(.6*2*np.pi*future/1000+.24), atol=1e-9)
        y[-5:] += .2
        self.assertIsNone(periodic_forecast(list(zip(t, y)), future))
        self.assertIsNone(periodic_forecast(list(zip(t, y*0)), future))

    def test_fast_reversal(self):
        args = options(["--online", "--fly", "--seed", "401", "--hz", ".6", "--phase", "90"])
        with closing(Run(args)) as run:
            while not run.done:
                run.advance()
            self.assertGreater(run.plan.periodic_updates, 0)
            self.assertTrue(run.course.clear)
            self.assertIn("reference y", run.sensor_text())

    def test_basis_and_switch(self):
        times = schedule()
        base = spline(times)
        plan = OnlinePlan(times, POINTS, FINISH, base)
        ref = table(base)
        original = ref.copy()
        tracker = Tracker("kf_timestamp", 6.)
        ms = plan.start_ms
        self.assertFalse(plan.update(ms, tracker))
        tracker.receive(Packet(0, ms-300, ms-260, -.4), ms)
        self.assertFalse(plan.update(ms, tracker))
        for i, tick in enumerate(plan.basis):
            before = plan.pva[:, :tick-ms+1].copy()
            tracker.receive(Packet(i+1, tick-40, tick, -.4), tick)
            if plan.update(tick, tracker):
                plan.refresh(tick, ref)
                np.testing.assert_allclose(plan.pva[:, :tick-ms+1], before, atol=1e-10)
                self.assertAlmostEqual(ref[plan.gate_ms, 1], plan.target, places=5)
        self.assertGreater(len(plan.history), 1)
        np.testing.assert_array_equal(ref[:ms], original[:ms])
        np.testing.assert_array_equal(ref[8000:], original[8000:])
        np.testing.assert_allclose(ref[:, [0, 2, 3, 5]], original[:, [0, 2, 3, 5]], atol=1e-10)
        self.assertTrue(np.isfinite(ref).all())

    def test_online_and_reset_with_no_packets(self):
        with closing(Run(options(["--fly", "--online"]))) as run:
            fixed = run.ref.copy()
            while not run.done:
                run.advance()
            self.assertTrue(run.course.clear)
            self.assertGreater(run.course.margins[1], .30)
            self.assertLess(abs(run.course.events[1][2]), .08)
            self.assertLess(np.linalg.norm(state(run.scene.data)[:3]-POINTS[-1]), .05)
            run.args.drop = 1.
            run.reset(True)
            while not run.done:
                run.advance()
            self.assertEqual(run.plan.history, [])
            np.testing.assert_array_equal(run.ref, fixed)
            self.assertLess(run.course.margins[1], .04)


if __name__ == "__main__":
    unittest.main()
