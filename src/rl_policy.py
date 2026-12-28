"""Pure NumPy features and rollout-time actor. No simulator truth or torch here."""
from pathlib import Path
from typing import NamedTuple

import numpy as np

from timing_plan import SHIFTS, HOLD_MS, DECIDE_MS

WEIGHTS = Path(__file__).with_name("ppo_results") / "actor.npz"
DELTA = np.array([-.24, -.14, -.06, 0., .06, .14, .24])
OFFSETS = np.asarray(SHIFTS)
TIMING_FEATURES = 10
LATERAL_FEATURES = 14


def motion_features(history, vy):
    """Last four KF positions relative to the rail center, plus KF velocity."""
    y = history[..., -1]
    return np.stack((y/.6, vy/1.5, (y-history[..., -2])/.15,
                     (y-history[..., -3])/.30, (y-history[..., -4])/.45), axis=-1)


def timing_features(margins, verified, motion):
    # Each candidate gets a score from the same small neural network.
    # No rule-based utility, recommended action or true future position is supplied.
    n = len(motion)
    fixed = np.stack((OFFSETS/600, abs(OFFSETS)/600, OFFSETS == HOLD_MS), axis=-1)
    return np.concatenate((margins[..., None]/.38, np.broadcast_to(fixed, (n, 7, 3)),
                           np.broadcast_to(verified[:, None, None], (n, 7, 1)),
                           np.broadcast_to(motion[:, None, :], (n, 7, 5))), axis=-1).astype('f')


def lateral_features(motion, left, shift, target, profile, previous):
    # profile contains the current reference through the slab, relative to nominal Y.
    y = motion[:, 0]*.6
    future = np.clip(y + motion[:, 1]*1.5*left, -.6, .6)
    extra = np.stack(((left-.56)/.30, shift/600, target/.55, previous/.24,
                      profile[:, 0]/.6, profile[:, 9]/.6, profile[:, -1]/.6,
                      (y-target)/.6, (future-target)/.6), axis=1)
    return np.concatenate((motion, extra), axis=1).astype('f')


def correction(action, target, left):
    """Bound each increment by the same remaining-time budget as OnlinePlan."""
    raw = DELTA[action] * np.minimum(1., 2.*left**3/.24)
    dy = np.clip(target + raw, -.55, .55) - target
    return np.where(abs(dy) < .015, 0., dy)


def observation(samples, now, vy):
    """Samples already contain offsets relative to the rail center."""
    recent = samples[-4:]
    if len(recent) != 4 or any(ms != now-300+i*100 for i, (ms, _) in enumerate(recent)):
        return None
    return motion_features(np.array([[y for _, y in recent]]), np.array([vy]))


class Decision(NamedTuple):
    ms: int
    head: str
    y_offset: float
    vy: float
    choice: int
    probabilities: np.ndarray
    applied: float

    def describe(self):
        action = (f"arrival {self.applied:+.0f} ms" if self.head == "timing" else
                  f"delta Y {100*DELTA[self.choice]:+3.0f} -> {100*self.applied:+6.2f} cm")
        return (f"{self.ms*.001:.2f} s | {self.y_offset*100:+6.2f} cm | {self.vy:+5.2f} m/s"
                f" | {100*self.probabilities[self.choice]:5.1f}% | {action}")


class Actor:
    def __init__(self, path=WEIGHTS):
        with np.load(path, allow_pickle=False) as archive:
            self.params = dict(archive)
        if not np.array_equal(self.params["shifts"], OFFSETS):
            raise ValueError("Incompatible timing action order")
        self.previous = 0.
        self.calls = []

    def logits(self, head, x):
        for i in (0, 2, 4):
            x = x @ self.params[f"{head}.{i}.weight"].T + self.params[f"{head}.{i}.bias"]
            if i < 4:
                x = np.tanh(x)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite PPO logits")
        return x

    def select(self, head, x):
        scores = self.logits(head, x).reshape(7)
        weights = np.exp(scores.astype(float) - scores.max())
        return int(scores.argmax()), weights / weights.sum()

    def choose_time(self, samples, vy, margins):
        motion = observation(samples, DECIDE_MS, vy)
        if motion is None:
            return None
        x = timing_features(np.array([[margins.get(k, 0.) for k in SHIFTS]]),
                            np.array([bool(margins)]), motion)
        choice, probs = self.select("timing", x)
        shift = SHIFTS[choice]
        self.calls.append(Decision(DECIDE_MS, "timing", samples[-1][1], vy, choice, probs, shift))
        return shift

    def move(self, plan, ms, vy):
        motion = observation(plan.samples, ms, vy)
        if motion is None:
            return 0.
        left = np.array([(plan.gate_ms-ms)*.001])
        target = np.array([plan.target-plan.nominal])
        profile = plan.pva[0, plan.probes-plan.start_ms, 1] - plan.nominal
        x = lateral_features(motion, left, np.array([plan.gate_ms-self.nominal_ms]),
                             target, profile[None], np.array([self.previous]))
        choice, probs = self.select("lateral", x)
        self.previous = float(correction(choice, target, left)[0])
        self.calls.append(Decision(ms, "lateral", plan.samples[-1][1], vy, choice, probs, self.previous))
        return self.previous
