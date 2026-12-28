from contextlib import closing
import unittest
import numpy as np

import gate_state
from sensing import Packet, Sensor, SensorConfig, Tracker
from run_gate import Run, options
from sensor_experiment import generate, replay
from dynamic_gate import Motion


class SensorTests(unittest.TestCase):
    def test_lag_and_occlusion_in_flight_packets(self):
        sensor = Sensor(0, SensorConfig(0, 40, 0, 200))
        got = {}
        for t in range(4241):
            for p in sensor.tick(t, t*.001):
                got[t] = p
        self.assertEqual(got[40], Packet(0, 0, 40, 0.))
        self.assertAlmostEqual(got[500].z, .460)
        self.assertEqual(got[4020].sample_ms, 3980)
        self.assertFalse(any(t in got for t in range(4040, 4240)))
        self.assertEqual(got[4240].sample_ms, 4200)
        self.assertEqual(sensor.occluded, 10)

    def test_freshness_and_duplicates(self):
        k = Tracker("kf_timestamp", 6.)
        first = Packet(0, 0, 40, -.5)
        self.assertIsNone(k.query(20))
        with self.assertRaises(ValueError):
            k.receive(first, 39)
        self.assertTrue(k.receive(first, 40))
        self.assertFalse(k.receive(first, 60))
        self.assertEqual(k.query(60).age_ms, 60)
        self.assertEqual(k.query(60, 300).target_ms, 360)
        with self.assertRaises(ValueError):
            k.query(20)

    def test_matrix_reference_including_missing_frame(self):
        k = gate_state.GateKF(.02, 6.)
        x = np.array([-.5, 0.])
        P = np.diag([.0004, 4.])
        k.update(0, x[0])
        for dt in (.02, .02, .007):
            F = np.array([[1., dt], [0., 1.]])
            G = np.array([dt*dt/2, dt])
            x, P = F@x, F@P@F.T+36*np.outer(G, G)
        xp, pp = k.predict(47)
        np.testing.assert_allclose(xp, x)
        np.testing.assert_allclose(pp, P)
        K = P[:, 0]/(P[0, 0]+.0004)
        corrected = x + K*(-.453-x[0])
        Pnew = P-np.outer(K, P[0])
        self.assertTrue(k.update(47, -.453))
        x1, p1 = k.predict(47)
        np.testing.assert_allclose(x1, corrected)
        np.testing.assert_allclose(p1, Pnew, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(p1).min(), 0.)

    def test_queries_do_not_change_history(self):
        readings = []
        for period in (5, 100):
            tracker = Tracker("kf_timestamp", 6.)
            sensor = Sensor(7)
            out = []
            for t in range(1001):
                for p in sensor.tick(t, np.sin(.002*t)):
                    tracker.receive(p, t)
                if t % period == 0:
                    forecast = tracker.query(t, 300)
                    if t > 0 and t % 100 == 0:
                        out.append([forecast.y, forecast.vy, *forecast.covariance.ravel()])
                        est = tracker.query(t)
                        self.assertAlmostEqual(forecast.y, est.y+.3*est.vy)
            readings.append(out)
        np.testing.assert_allclose(*readings, atol=1e-12)

    def test_future_truth_not_visible(self):
        def trace(change):
            k = Tracker("kf_timestamp", 6.)
            sensor = Sensor(0, SensorConfig(drop=0))
            for t in range(501):
                for p in sensor.tick(t, t*.001 + (change if t > 460 else 0.)):
                    k.receive(p, t)
            return k.query(500, 600).y
        self.assertEqual(trace(1.e6), trace(0))

    def test_cv_offset_and_query_time(self):
        trackers = [Tracker(method, 0.) for method in ("kf_arrival", "kf_timestamp")]
        for k in trackers:
            for i in range(51):
                t = 20*i
                k.receive(Packet(i, t, t+40, -1.5+t*.001), t+40)
        a, b = [k.query(1040) for k in trackers]
        self.assertAlmostEqual(b.vy, a.vy)
        self.assertAlmostEqual(b.y-a.y, .04*b.vy)
        self.assertAlmostEqual(b.y, -.46, places=4)
        self.assertAlmostEqual(trackers[1].query(1040, 300).y, -.16, places=4)

    def test_live_matches_offline_and_reset(self):
        truth, frames = generate(Motion(), SensorConfig(blackout_ms=200), 0)
        est = replay(frames, "kf_timestamp", 6.)
        with closing(Run(options(["--hide", "200"]))) as run:
            for i in range(226):
                if i:
                    for _ in range(4):
                        run.advance()
                p = run.tracker.query(run.scene.ms)
                if p is None:
                    self.assertTrue(np.isnan(est[i, 0]))
                else:
                    np.testing.assert_allclose([p.y, p.vy], est[i, :2], atol=1e-12)
                self.assertAlmostEqual(run.scene.center[1], truth[i, 0])
            self.assertEqual(run.sensor.occluded, 10)
            run.reset(False)
            self.assertIsNone(run.tracker.query(0))

    def test_complete_loss(self):
        with closing(Run(options(["--drop", "1"]))) as run:
            for _ in range(50):
                run.advance()
            self.assertIn("waiting", run.sensor_text())
            self.assertIsNone(run.tracker.query(run.scene.ms))
