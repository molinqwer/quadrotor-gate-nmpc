"""Fast 1- or 8-decision gate episodes. Reuse the KF, rail and actual spline bases.

The plant in this training environment tracks its reference perfectly. Ground
truth is used only to simulate packets and to score actions. Test with MuJoCo.
"""
from pathlib import Path
import argparse
import numpy as np

from dynamic_gate import CENTER, Motion, HALF_Y, HALF_Z, DEPTH, RADIUS
from gate_run import POINTS, FINISH, schedule, spline
from online_plan import OnlinePlan, periodic_forecast
from sensing import Sensor, SensorConfig, Tracker
from timing_plan import ArrivalSelector, DECIDE_MS, SHIFTS, HOLD_MS
from rl_policy import motion_features, timing_features, lateral_features, correction, OFFSETS

CACHE = Path(__file__).parent / ".cache" / "ppo_scenarios.npz"
TICKS = np.arange(100, 4201, 100)
LEFT = np.arange(860, 250, -100)*.001


def templates():
    times = schedule()
    base = spline(times)
    plan = OnlinePlan(times, POINTS, FINISH, base)
    return ArrivalSelector(times, POINTS, FINISH, base, plan,
                           HALF_Y-RADIUS, HALF_Z-RADIUS, DEPTH+RADIUS)


class Geometry:
    def __init__(self):
        selector = templates()
        plans = [selector.plans[s] for s in SHIFTS]
        self.ticks = np.array([list(p.basis) for p in plans])
        self.probes = np.stack([p.probes for p in plans])
        self.base = np.stack([p.pva[0, p.probes-p.start_ms, 1]-p.nominal for p in plans])
        self.gains = np.zeros((7, 7, 19))
        for i, p in enumerate(plans):
            for j, (ms, curve) in enumerate(p.basis.items()):
                valid = p.probes >= ms
                self.gains[i, j, valid] = curve[0, p.probes[valid]-ms]
        order = [list(selector.plans).index(s) for s in SHIFTS]
        self.vertical = selector.vertical[order]
        self.response = selector.responses[order]
        self.penalty = selector.shift_cost
        self.width = selector.width

    def score(self, profile, truth, i):
        return np.minimum(self.vertical[i], self.width - abs(profile-truth).max(axis=-1))


def simulate(seed, geometry):
    # Scenario and observation generators use independent streams.
    rng = np.random.default_rng([seed, 836])
    if rng.random() < .40:
        gate = Motion("sine", seed, rng.uniform(.3,.6), rng.uniform(.2,.86), rng.uniform(-np.pi,np.pi))
    else:
        gate = Motion("random", seed)
    sensor = Sensor(seed, SensorConfig())
    tracker = Tracker("kf_timestamp", 6.)
    y, vy = [], []
    for ms in range(0, TICKS[-1]+1, 20):
        for packet in sensor.tick(ms, gate.sample(ms)[0]):
            tracker.receive(packet, ms)
        if ms and ms % 100 == 0:
            est = tracker.query(ms)
            y.append(est.y-CENTER[1] if est else 0.)
            vy.append(est.vy if est else 0.)
    n = DECIDE_MS//100
    # This is the same 2.70 s observation cut as in flight.
    pred = periodic_forecast(list(zip(TICKS[:n], y[:n])), geometry.probes)
    motion = motion_features(np.lib.stride_tricks.sliding_window_view(np.array(y), 4),
                             np.array(vy[3:]))
    truth = np.asarray([[gate.sample(int(ms))[0]-CENTER[1] for ms in p] for p in geometry.probes])
    # A periodic episode only learns the arrival action. Approximate later
    # deterministic tracking with the optimizer's first correction.
    forecast = np.zeros(7)
    automatic = np.zeros(7)
    if pred is not None:
        worst = np.max(abs(geometry.response-np.clip(pred[:,None,:],-.6,.6)), axis=2)
        idx = np.argmin(worst+geometry.penalty, axis=1)
        forecast = np.minimum(geometry.width-worst[np.arange(7), idx], geometry.vertical)
        automatic = geometry.score(geometry.response[np.arange(7), idx], truth, np.arange(7))
    return motion, truth, forecast, automatic, pred is not None


def build(count, path=CACHE):
    geom = Geometry()
    data = []
    for i in range(count):
        data.append(simulate(100000+i, geom))
        if (i+1) % 1000 == 0:
            print("Episodes generated", i+1, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{key: np.asarray(items) for key, items in zip(
        ("motion", "truth", "forecast", "automatic", "verified"), zip(*data))})


class Episodes:
    def __init__(self, path=CACHE):
        self.geo = Geometry()
        with np.load(path, allow_pickle=False) as z:
            self.__dict__.update(dict(z))
        self.timing = timing_features(self.forecast, self.verified, self.motion[:,DECIDE_MS//100-4])

    def begin(self, ids, times):
        self.i = times
        self.ids = ids
        self.profile = self.geo.base[times].copy()
        self.previous = self.target = np.zeros(len(ids))
        self.truth_y = self.truth[ids, times]
        self.margin = self.geo.score(self.profile, self.truth_y, times)

    def obs(self, tick):
        motion = self.motion[self.ids, self.geo.ticks[self.i, tick]//100-4]
        return lateral_features(motion, np.full(len(self.i), LEFT[tick]), OFFSETS[self.i],
                                self.target, self.profile, self.previous)

    def step(self, tick, action):
        dy = correction(action, self.target, LEFT[tick])
        self.profile += dy[:,None]*self.geo.gains[self.i, tick]
        self.previous = dy
        self.target = self.target + dy
        self.margin = self.geo.score(self.profile, self.truth_y, self.i)
        return -.10*abs(dy) - .04*(dy/np.minimum(.24, 2*LEFT[tick]**3))**2


def end_reward(margin):
    return 4.*margin - 3.*np.maximum(.15-margin, 0.) - 1.*(margin < 0.)


def timing_cost(action):
    return 4.*(.10*abs(OFFSETS[action])*.001 + .07*(OFFSETS[action] == HOLD_MS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=12000)
    build(parser.parse_args().count)
