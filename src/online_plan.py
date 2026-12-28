"""Fixed schedule, moving gate 2. Input is a timestamped estimate, never gate truth."""
import numpy as np
from scipy.interpolate import make_interp_spline


def periodic_forecast(samples, query_ms):
    """Fit a sinusoid to KF history, accepting only a good held-out prediction."""
    if len(samples) < 25:
        return None
    stamps, offsets = np.asarray(samples[-30:]).T
    if stamps[-1] - stamps[0] > 3300:
        return None
    frequencies = np.arange(10, 101) * .01
    w = frequencies * (2*np.pi/1000)
    phase = w[:, None] * (stamps - stamps[-1])
    X = np.stack((np.sin(phase), np.cos(phase)), axis=-1)
    # Fit on the older observations. Reserve 5 recent estimates for validation.
    train = X[:, :-5]
    coef = (np.linalg.pinv(train) @ offsets[:-5])
    error = (X @ coef[..., None])[..., 0] - offsets
    k = np.argmin(np.mean(error[:, :-5]**2, axis=1))
    if (np.linalg.norm(coef[k]) < .12 or np.mean(error[k, :-5]**2) > .045**2
            or np.mean(error[k, -5:]**2) > .06**2):
        return None
    a, b = np.linalg.lstsq(X[k], offsets, rcond=None)[0]
    angle = w[k] * (query_ms - stamps[-1])
    return a*np.sin(angle) + b*np.cos(angle)


class OnlinePlan:
    def __init__(self, times, points, finish, base, *, prepare_from=None):
        self.gate_ms = round(1000 * times[1])
        self.nominal = self.target = points[2, 1]
        self.history = []
        self.samples = []
        self.periodic_updates = 0
        self.lateral_actor = None
        # Probe the nominal overlap of the vehicle envelope and the gate slab.
        self.probes = self.gate_ms + np.arange(-270, 271, 30)
        # A unit change at the gate and at slab exit, vanishing by gate 3.
        # Linear superposition preserves C2 at each switch. No measurements
        # or motion parameters are used to prepare these geometry-only bases.
        first_update = 100 * ((self.gate_ms - 900 + 99)//100)
        self.start_ms = first_update if prepare_from is None else min(prepare_from, first_update)
        self.end_ms = round(1000*finish)
        grid = np.arange(self.start_ms, self.end_ms+1)/1000
        self.pva = np.array([base(grid, d) for d in range(3)])
        self.basis = {}
        bc = [(1, 0.), (2, 0.)]
        for ms in range(first_update, self.gate_ms-250, 100):
            knots = [ms*.001, times[1], times[1]+.30, times[2], finish]
            curve = make_interp_spline(knots, [0.,1.,1.,0.,0.], k=5, bc_type=(bc, bc))
            t = grid[ms-self.start_ms:]
            self.basis[ms] = np.array([curve(t, d) for d in range(3)])

    def update(self, ms, tracker):
        # Start after gate 1. Freeze the target before the crossing.
        left = self.gate_ms - ms
        if ms % 100 or left <= 250:
            return False
        current = tracker.query(ms)
        if current is None or current.age_ms > 200:
            return False
        self.samples.append((ms, current.y - self.nominal))
        if ms not in self.basis:
            return False
        pred = tracker.query(ms, left)
        if pred is None or pred.age_ms > 200:
            return False
        if self.lateral_actor is not None:
            change = self.lateral_actor.move(self, ms, current.vy)
            return self.apply_change(ms, pred, change, False)
        nominal = self.nominal
        # Bound extrapolation to the known rail and discount long CV forecasts.
        weight = min(.80, (500 / left)**2)
        aim = nominal + weight * np.clip(pred.y - nominal, -.60, .60)
        # The jerk needed for a position correction scales as delta_y / time^3.
        # This is a smoothing heuristic, not an actuator feasibility certificate.
        budget = 2. * (left * .001)**3
        change = np.clip(aim - self.target, -budget, budget)
        probes = self.probes[self.probes >= ms]
        forecast = periodic_forecast(self.samples, probes)
        if forecast is not None:
            # Evaluate the actual unit spline at each probe. Choose the shift
            # that minimizes worst lateral error through the whole gate slab.
            ref = self.pva[0, probes-self.start_ms, 1]
            gain = self.basis[ms][0, probes-ms]
            shifts = np.linspace(-.6, .6, 241) + nominal - self.target
            shifts = np.clip(shifts, -budget, budget)
            errors = ref - (nominal + np.clip(forecast, -.6, .6))
            worst = np.max(np.abs(errors + shifts[:, None]*gain), axis=1)
            change = shifts[np.argmin(worst + .01*np.abs(shifts))]
        return self.apply_change(ms, pred, change, forecast is not None)

    def apply_change(self, ms, pred, change, periodic):
        if abs(change) < .015:
            return False
        self.pva[:, ms-self.start_ms:, 1] += change*self.basis[ms]
        self.target += change
        self.periodic_updates += int(periodic)
        self.history.append((ms, pred.age_ms, pred.y, self.target))
        return True

    def rows(self, ms):
        from gate_run import table
        # Same 1 ms sampling and attitude/rate convention as the fixed baseline.
        values = self.pva[:, ms-self.start_ms:]
        return table(lambda t, d: values[d])[:-1]

    def refresh(self, ms, ref):
        ref[ms:self.end_ms] = self.rows(ms)
