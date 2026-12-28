"""Causal position-only sensor and estimators. No imports from the simulator."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from gate_state import GateKF

PERIOD = 20  # ms
OCC_START = 4000
METHODS = ("difference", "lowpass", "kf_arrival", "kf_timestamp")


@dataclass(frozen=True)
class SensorConfig:
    noise_m: float = .02
    delay_ms: int = 40
    drop: float = .05
    blackout_ms: int = 0

    def __post_init__(self):
        if not (0 <= self.drop <= 1 and 0 <= self.noise_m < math.inf
                and isinstance(self.delay_ms, int) and self.delay_ms >= 0
                and isinstance(self.blackout_ms, int) and self.blackout_ms >= 0):
            raise ValueError("Invalid sensor parameters")


@dataclass(frozen=True)
class Packet:
    seq: int
    sample_ms: int
    arrival_ms: int
    z: float
    gate_id: int = 2


class Sensor:
    """One capture every 20 ms, then FIFO delivery. No peeking at future samples."""
    def __init__(self, seed, config=SensorConfig()):
        self.config = config
        self.rng = np.random.default_rng([seed, 927])
        self.queue = deque()
        self.next_sample = 0
        self.dropped = self.occluded = 0

    def tick(self, ms, y):
        """Call on every simulator tick, or exactly on capture and delivery ticks."""
        c = self.config
        if ms > self.next_sample:
            raise ValueError("Skipped a sensor capture tick")
        if ms == self.next_sample:
            self.next_sample += PERIOD
            # Draw even on lost frames: paired experiments share identical noise.
            z = float(y) + self.rng.normal(0, c.noise_m)
            lose = self.rng.random() < c.drop
            if OCC_START <= ms < OCC_START + c.blackout_ms:
                self.occluded += 1
            elif lose:
                self.dropped += 1
            else:
                self.queue.append(Packet(ms//PERIOD, ms, ms+c.delay_ms, z))
        delivered = []
        while self.queue and self.queue[0].arrival_ms <= ms:
            delivered.append(self.queue.popleft())
        return delivered


@dataclass(frozen=True)
class Prediction:
    target_ms: int
    age_ms: int
    y: float
    vy: float
    covariance: np.ndarray | None


class Tracker:
    """Consume delivered packets only. A query before initialization returns None."""
    def __init__(self, method, param, noise_m=.02):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.alpha = method, param
        self.kf = GateKF(noise_m, param, PERIOD) if method.startswith("kf_") else None
        if self.kf is None and not 0 < param <= 1:
            raise ValueError("Low-pass weight must belong to (0, 1]")
        self.last = None
        self.y = self.vy = 0.

    def receive(self, p, now):
        if p.gate_id != 2 or not 0 <= p.sample_ms <= p.arrival_ms <= now:
            raise ValueError("Wrong gate or packet not yet available")
        if self.last and (p.seq <= self.last.seq or p.sample_ms <= self.last.sample_ms):
            return False
        if self.kf is not None:
            stamp = p.sample_ms if self.method == "kf_timestamp" else p.arrival_ms
            if not self.kf.update(stamp, p.z):
                return False
        elif self.last is None:
            self.y = p.z
        else:
            # Preserve the elapsed time on packet loss, including in the EMA.
            dt_ms = p.sample_ms-self.last.sample_ms
            w = 1. if self.method == "difference" else 1-(1-self.alpha)**(dt_ms/PERIOD)
            filtered = self.y + w*(p.z-self.y)
            self.vy = (filtered-self.y)*1000/dt_ms
            self.y = filtered
        self.last = p
        return True

    def query(self, now, horizon_ms=0):
        if horizon_ms < 0 or (self.last and now < self.last.arrival_ms):
            raise ValueError("Query requires already delivered data and a nonnegative horizon")
        if self.last is None:
            return None
        target = now+horizon_ms
        age = now-self.last.sample_ms
        if self.kf is not None:
            x, P = self.kf.predict(target)
            return Prediction(target, age, float(x[0]), float(x[1]), P)
        # Like kf_arrival, use delivery time as the timestamp of the estimate.
        y = self.y + .001*(target-self.last.arrival_ms)*self.vy
        return Prediction(target, age, y, self.vy, None)
