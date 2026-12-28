import importlib.util
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from rl_policy import (Actor, OFFSETS, TIMING_FEATURES, LATERAL_FEATURES,
                       correction, observation)
from run_gate import Run, options, state


class PolicyTests(unittest.TestCase):
    def test_x2_force_does_not_change_gate_or_stack_and_reset_clears_it(self):
        with closing(Run(options(["--fly", "--ppo", "--mode", "random", "--seed", "8030"]))) as r:
            s = r.scene
            # Isolate F = ma from the X2 model's velocity-dependent air forces.
            s.model.opt.density = s.model.opt.viscosity = 0.
            initial = state(s.data).copy()
            s.data.xfrc_applied[s.drone_id, 1] = .25  # Simulate an existing mouse force.
            before = s.data.xfrc_applied.copy()
            r.advance()
            baseline = state(s.data).copy()
            gate = s.center.copy()
            r.reset(True)
            s.data.xfrc_applied[:] = before
            r.push()
            r.push()
            r.advance()
            # Same first motor command. Only the X2's world Y velocity gains F*dt/m.
            delta_v = state(s.data)[3:6] - baseline[3:6]
            mass = s.model.body_mass[s.drone_id]
            np.testing.assert_allclose(delta_v, [0., 3.*.005/mass, 0.], atol=1e-10)
            np.testing.assert_array_equal(s.center, gate)
            np.testing.assert_array_equal(s.data.xfrc_applied, before)
            self.assertIn("245 ms", r.flight_status(False))
            r.push()
            self.assertEqual(r.push_until_ms, 255)
            while s.ms < 255:
                r.advance()
            self.assertNotIn("X2 +Y", r.flight_status(False))
            r.push()
            r.reset(True)
            self.assertEqual(s.ms, 0)
            self.assertEqual(r.push_until_ms, 0)
            np.testing.assert_array_equal(s.data.xfrc_applied, 0.)
            np.testing.assert_allclose(state(s.data), initial, atol=1e-12)
            self.assertIn("PAUSED", r.flight_status(True))

    def test_observation_needs_current_and_three_preceding_estimates(self):
        samples = [(2400, -.2), (2500, -.1), (2600, .0), (2700, .1)]
        self.assertIsNone(observation(samples[1:], 2700, 1.))
        self.assertIsNone(observation(samples, 2800, 1.))
        self.assertIsNone(observation(samples + [(2800, .2)], 2700, 1.))
        np.testing.assert_allclose(observation(samples, 2700, 1.),
                                   [[1/6, 2/3, 2/3, 2/3, 2/3]])

    def test_increment_limits_and_dead_zone(self):
        left = np.array([.86, .86, .26, .26, .86])
        target = np.array([.50, -.50, 0., 0., .54])
        np.testing.assert_allclose(correction([6, 0, 6, 4, 6], target, left),
                                   [.05, -.05, 2*.26**3, 0., 0.])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Training dependencies optional")
    def test_torch_export_and_numpy_inference_agree(self):
        import torch
        from train_ppo import Agent, export
        torch.manual_seed(44)
        agents = [Agent(True), Agent(False)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.npz"
            export(agents, path, 44, 0)
            actor = Actor(path)
            for agent, head, shape in zip(agents, ("timing", "lateral"),
                                          [(1, 7, TIMING_FEATURES), (1, LATERAL_FEATURES)]):
                x = torch.randn(*shape)
                dist, _ = agent(x)
                choice, probs = actor.select(head, x.numpy())
                np.testing.assert_allclose(probs, dist.probs.detach().numpy()[0], atol=1.e-6)
                self.assertEqual(choice, int(dist.probs.argmax()))

    def test_missing_measurements_skip_both_decisions(self):
        with closing(Run(options(["--fly", "--ppo", "--drop", "1"]))) as r:
            while r.scene.ms < 3700:
                r.advance()
            self.assertEqual(r.actor.calls, [])
            self.assertEqual(r.timing.reason, "stale")
            self.assertEqual(r.plan.gate_ms, 3860)
            self.assertFalse(r.plan.history)

    def test_random_gate_decisions_and_f6(self):
        with closing(Run(options(["--fly", "--ppo", "--mode", "random", "--seed", "8030"]))) as r:
            while not r.done:
                r.advance()
            calls = r.actor.calls
            self.assertTrue(r.course.clear)
            self.assertEqual([c.ms for c in calls], [2700, *range(3000, 3700, 100)])
            self.assertEqual(OFFSETS[calls[0].choice], 0)
            for c in calls:
                self.assertAlmostEqual(float(c.probabilities.sum()), 1.)
                self.assertEqual(c.choice, c.probabilities.argmax())
            self.assertAlmostEqual(sum(c.applied for c in calls[1:]), r.plan.target-r.plan.nominal)
            self.assertIn("decisions 8", r.sensor_text())
            self.assertAlmostEqual(r.course.margins[1], .2362, delta=.002)
            r.toggle_timing()
            self.assertIsNone(r.actor)
            self.assertEqual(r.scene.ms, 0)
            while not r.done:
                r.advance()
            self.assertEqual(r.timing.shift_ms, 0)
            self.assertAlmostEqual(r.course.margins[1], -.0338, delta=.002)
            r.toggle_timing()
            self.assertEqual(r.actor.calls, [])

    def test_plane_crossing_alone_does_not_certify_clearance(self):
        args = options(["--fly", "--ppo", "--mode", "random", "--seed", "20081"])
        with closing(Run(args)) as run:
            while not run.done:
                run.advance()
            self.assertIsNone(run.course.contact)
            self.assertEqual([event[0] for event in run.course.events], [1, 2, 3])
            # The moving frame closes on the vehicle after the COM crosses G2.
            self.assertAlmostEqual(run.course.margins[1], -.1466, delta=.002)
            self.assertFalse(run.course.clear)

    def test_periodic_gate_uses_one_decision_then_spline_optimizer(self):
        args = options(["--fly", "--ppo", "--hz", ".6", "--phase", "220.5", "--seed", "9112"])
        with closing(Run(args)) as r:
            while not r.done:
                r.advance()
            self.assertTrue(r.course.clear)
            self.assertEqual(len(r.actor.calls), 1)
            self.assertEqual(r.plan.gate_ms, 4460)
            self.assertIsNone(r.plan.lateral_actor)
            self.assertGreater(r.plan.periodic_updates, 0)


if __name__ == "__main__":
    unittest.main()
