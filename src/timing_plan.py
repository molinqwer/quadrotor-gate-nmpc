"""Causal gate-2 arrival selection for the X2 course. Times in ms unless noted."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_interp_spline

from online_plan import OnlinePlan, periodic_forecast


DECIDE_MS = 2700
HOLD_MS = 600  # arrival shift, including 100 ms at rest
SHIFTS = (-200, -100, 0, 100, 200, 300, HOLD_MS)


def _step(t, start, end):
    """Seventh order, zero velocity, acceleration and jerk at both ends."""
    h = end - start
    u = np.clip((t-start)/h, 0., 1.)
    return (u**4 * (35 + u*(-84 + u*(70-20*u))),
            140*u**3*(1-u)**3/h,
            420*u**2*(1-u)**2*(1-2*u)/h**2)


def _integrated_step(t, start, duration):
    # Integral of the smooth velocity transition from 0 to 1.
    u = np.clip((t-start)/duration, 0., 1.)
    s = u**3 * (10 + u*(-15 + 6*u))
    ds = 30*u**2*(1-u)**2/duration
    distance = duration*u**4*(2.5 - 3*u + u*u) + np.maximum(t-start-duration, 0.)
    return distance, s, ds


def clock(t, gate, shift_ms, restore):
    """Map simulation seconds to baseline seconds, returning phase, rate and acceleration."""
    start = DECIDE_MS*.001
    delay = shift_ms*.001
    crossing = gate + delay
    if shift_ms == HOLD_MS:
        # Ease from nominal speed to zero over 600 ms. The integral of
        # the speed ramp advances the baseline by exactly 300 ms.
        resume = start + .7
        brake = _integrated_step(t, start, .6)
        curve = make_interp_spline(
            [resume, crossing, restore], [start+.3, gate, restore], k=7,
            bc_type=([(1, 0.), (2, 0.), (3, 0.)], [(1, 1.), (2, 0.), (3, 0.)]))
        return tuple(np.where(t < resume, y-a, np.where(t < restore, curve(t, d), y))
                     for d, (y, a) in enumerate(zip((t, 1., 0.), brake)))
    lag, rate, accel = (delay*x for x in _step(t, start, crossing))
    # At G2 and G3 the clock runs at nominal speed, without a jump in jerk.
    s, ds, dds = _step(t, crossing, restore)
    return t-lag+delay*s, 1-rate+delay*ds, -accel+delay*dds


def retimed(base, gate, shift_ms, restore):
    def sample(t, d):
        phase, rate, accel = clock(t, gate, shift_ms, restore)
        if d == 0:
            return base(phase)
        if d == 1:
            return base(phase, 1)*rate[..., None]
        if d == 2:
            return base(phase, 2)*rate[..., None]**2 + base(phase, 1)*accel[..., None]
        raise ValueError("Only position, velocity and acceleration are used.")
    return sample


@dataclass(frozen=True)
class Score:
    shift_ms: int
    margin_m: float
    utility: float


class ArrivalSelector:
    """Prepare motion templates before flight. Only the past KF estimates pick one."""
    tick = DECIDE_MS

    def __init__(self, times, points, finish, base, baseline, half_width, half_height, slab):
        self.nominal_ms = baseline.gate_ms
        self.switch_position = base(DECIDE_MS*.001)
        self.shift_ms = 0
        self.reason = "pending"
        self.scores = []
        self.plans = {0: baseline}
        self.prepared = {}
        for shift in SHIFTS:
            if not shift:
                continue
            knots = times.copy()
            knots[1] += shift*.001
            path = retimed(base, times[1], shift, times[2])
            plan = OnlinePlan(knots, points, finish, path, prepare_from=DECIDE_MS)
            # Sample the occupied interval in the new clock, including its ends.
            inside = np.flatnonzero(np.abs(plan.pva[0, :, 0]-points[2, 0]) <= slab)
            plan.probes = plan.start_ms + np.rint(np.linspace(inside[0], inside[-1], 19)).astype(int)
            self.plans[shift] = plan
            self.prepared[shift] = plan.rows(DECIDE_MS)
        self.width = half_width
        self.height = half_height
        self.probes = np.stack([p.probes for p in self.plans.values()])
        # At the first lateral planning tick, simulate the same 241 offsets
        # as OnlinePlan. Only the response to a unit shift is precomputed.
        offsets = np.linspace(-.6, .6, 241)
        self.shift_cost = .01*np.abs(offsets)
        responses = []
        vertical = []
        for plan in self.plans.values():
            first = min(plan.basis)
            if first <= DECIDE_MS:
                raise ValueError("Arrival time must be decided before lateral corrections")
            pos = plan.pva[0, plan.probes-plan.start_ms]
            gain = plan.basis[first][0, plan.probes-first]
            responses.append(pos[:, 1]-points[2, 1] + offsets[:, None]*gain)
            vertical.append(self.height - np.max(np.abs(pos[:, 2]-points[2, 2])))
        self.responses = np.stack(responses)
        self.vertical = np.asarray(vertical)

    def choose(self, ms, baseline, actual, actor=None, vy=None):
        if ms != DECIDE_MS or self.reason != "pending":
            raise ValueError("Choose once at the scheduled decision tick")
        if not baseline.samples or baseline.samples[-1][0] != ms:
            self.reason = "stale"
            return baseline
        if np.linalg.norm(actual[:3]-self.switch_position) > .15:
            self.reason = "tracking error"
            return baseline
        predicted = periodic_forecast(baseline.samples, self.probes)
        if predicted is not None:
            self._score(predicted)
        if actor is not None:
            margins = {s.shift_ms: s.margin_m for s in self.scores}
            shift = actor.choose_time(baseline.samples, vy, margins)
            if shift is None:
                self.reason = "incomplete history"
                return baseline
            if predicted is None:
                actor.nominal_ms = self.nominal_ms
                self.plans[shift].lateral_actor = actor
        elif predicted is None:
            self.reason = "no verified period"
            return baseline
        else:
            best = max(self.scores, key=lambda x: x.utility)
            shift = best.shift_ms if best.utility > self.scores[0].utility + .035 else 0
        self.shift_ms = shift
        if not shift:
            self.reason = "keep"
            return baseline
        self.reason = "hold" if shift == HOLD_MS else ("early" if shift < 0 else "later")
        chosen = self.plans[shift]
        chosen.samples = baseline.samples.copy()
        return chosen

    def _score(self, predicted):
        errors = self.responses - np.clip(predicted[:, None, :], -.6, .6)
        worst = np.max(np.abs(errors), axis=2)
        idx = np.argmin(worst + self.shift_cost, axis=1)
        margins = np.minimum(self.width - worst[np.arange(len(idx)), idx], self.vertical)
        for shift, margin in zip(self.plans, margins):
            # Penalize schedule changes, especially a full stop. Units: metres.
            cost = .10*abs(shift)*.001 + (.07 if shift == HOLD_MS else 0.)
            self.scores.append(Score(shift, float(margin), float(margin-cost)))
