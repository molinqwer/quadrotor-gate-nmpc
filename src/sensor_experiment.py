"""Paired, offline evaluation on the same gate motion law as MuJoCo. No flight solve."""
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from dynamic_gate import Motion
from sensing import METHODS, OCC_START, PERIOD, Sensor, SensorConfig, Tracker

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sensor_results"
TIME = np.arange(0, 10000, PERIOD)
HORIZONS = (100, 300, 600)
SCENARIOS = {
    "noise": ("sine", SensorConfig(delay_ms=0, drop=0.)),
    "delayed": ("sine", SensorConfig(drop=0.)),
    "sine": ("sine", SensorConfig()),
    "static": ("static", SensorConfig()),
    "random": ("random", SensorConfig()),
    **{f"hidden_{ms}": ("sine", SensorConfig(blackout_ms=ms)) for ms in [100, 200, 300]},
}


def motion_for(mode, seed):
    if mode != "sine":
        return Motion(mode, seed)
    rng = np.random.default_rng([seed, 301])
    return Motion(mode, seed, rng.uniform(.25, .6), rng.uniform(.15, .4),
                  rng.uniform(0, 2*np.pi))


def generate(motion, cfg, seed):
    sensor = Sensor(seed, cfg)
    truth, frames = [], []
    # Only 20 ms scoring ticks needed here. Sensor.tick handles intermediate arrivals.
    for t in TIME.tolist():
        y, vy = motion.sample(t)
        truth.append((y, vy))
        frames.append(sensor.tick(t, y))
    return np.array(truth), frames


def replay(frames, method, param, coverage=False):
    # The only inputs to an estimator are packets and the clock.
    tracker = Tracker(method, param)
    out = np.full((len(TIME), 6), np.nan)  # y,v, sigma[y now,100,300,600]
    for i, (t, packets) in enumerate(zip(TIME.tolist(), frames)):
        for p in packets:
            tracker.receive(p, t)
        pred = tracker.query(t)
        if pred is None:
            continue
        out[i, :2] = pred.y, pred.vy
        if coverage and pred.covariance is not None:
            out[i, 2] = np.sqrt(pred.covariance[0, 0])
            for j, h in enumerate(HORIZONS):
                out[i, j+3] = np.sqrt(tracker.query(t, h).covariance[0, 0])
    return out


def errors(truth, est):
    e = np.full((len(TIME), 5), np.nan)
    e[:, :2] = est[:, :2]-truth
    for j, h in enumerate(HORIZONS):
        n = h//PERIOD
        # Same constant-velocity mean as the native queries. Only score targets in the episode.
        e[:-n, 2+j] = est[:-n, 0] + .001*h*est[:-n, 1] - truth[n:, 0]
    return e


def tune():
    dev = [generate(motion_for("sine", seed), SensorConfig(), seed) for seed in range(20)]
    grid = {"lowpass": [.04, .06, .08, .10, .14, .2, .3, .5, .8],
            "kf_timestamp": [.25, .5, 1., 1.5, 2., 3., 4., 6., 8., 12.]}
    params, scores = {"difference": 1.}, []
    for method, candidates in grid.items():
        costs = []
        for p in candidates:
            sq = [errors(y, replay(frames, method, p))[TIME >= 500, 3]**2 for y, frames in dev]
            costs.append(float(np.sqrt(np.nanmean(sq))))
            scores.append(dict(method=method, param=p, dev_rmse_300_m=costs[-1]))
        params[method] = candidates[np.argmin(costs)]
    params["kf_arrival"] = params["kf_timestamp"]
    return params, scores


def write_csv(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def recovery(err, frames, cfg):
    # Occlusion blocks captures. The gap in received data starts one delay later.
    first = next((i for i, batch in enumerate(frames)
                  if any(p.sample_ms >= OCC_START+cfg.blackout_ms for p in batch)), len(err))
    gap = (TIME >= OCC_START+cfg.delay_ms) & (np.arange(len(TIME)) < first)
    peak = float(np.max(np.abs(err[gap, 0])))
    good = np.abs(err[first:, 0]) < .05
    # Six consecutive samples span 100 ms. Report the start of the confirmed run.
    for i in range(len(good)-5):
        if good[i:i+6].all():
            return peak, i*PERIOD
    return peak, np.nan


def summarize(case, method, records, warm):
    mask = TIME >= 500 if warm else TIME < 500
    e = np.concatenate([r[0][mask] for r in records])
    sd = np.concatenate([r[1][mask] for r in records])
    row = dict(scenario=case, method=method, segment="main" if warm else "cold",
               ticks=len(e), unavailable=int(np.isnan(e[:, 0]).sum()),
               y_rmse_cm=100*np.sqrt(np.nanmean(e[:, 0]**2)),
               v_rmse_mps=np.sqrt(np.nanmean(e[:, 1]**2)))
    for col, h in enumerate(HORIZONS, 2):
        values = np.abs(e[:, col])
        row[f"n_{h}"] = int(np.isfinite(values).sum())
        row[f"median_{h}_cm"], row[f"p95_{h}_cm"] = 100*np.nanpercentile(values, [50, 95])
    for j, h in enumerate((0, *HORIZONS)):
        observed = e[:, 0 if j == 0 else j+1]
        valid = np.isfinite(observed) & np.isfinite(sd[:, j])
        row[f"coverage_{h}_pct"] = (100*np.mean(np.abs(observed[valid]) <= 1.96*sd[valid, j])
                                    if valid.any() else "")
    row.update(max_gap_peak_cm="", median_recovery_ms="", unrecovered="")
    if warm and case.startswith("hidden"):
        peaks, recoveries = np.array([r[2] for r in records]).T
        row.update(max_gap_peak_cm=100*max(peaks),
                   median_recovery_ms=np.nanmedian(recoveries) if np.isfinite(recoveries).any() else "",
                   unrecovered=int(np.isnan(recoveries).sum()))
    return row


def demo(params):
    cfg = SensorConfig(blackout_ms=200)
    truth, packets = generate(Motion(), cfg, 0)
    est = {method: replay(packets, method, params[method], True) for method in METHODS}
    rows = []
    for i, t in enumerate(TIME.tolist()):
        p = packets[i][0] if packets[i] else None
        row = dict(ms=t, true_y=truth[i, 0], true_v=truth[i, 1],
                   sample_ms=p.sample_ms if p else "", z=p.z if p else "")
        for method, arr in est.items():
            for k, val in zip(("y", "v", "s0", "s100", "s300", "s600"), arr[i]):
                if k.startswith("s") and not method.startswith("kf"):
                    continue
                row[method+"_"+k] = round(float(val), 7) if np.isfinite(val) else None
        rows.append(row)
    write_csv("trace.csv", rows)
    template = ROOT / "sensor_report.template.html"
    page = template.read_text(encoding="utf-8").replace("/*TRACE*/[]", json.dumps(rows, allow_nan=False))
    (OUT/"inspect.html").write_text(page, encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    params, scores = tune()
    print("Development parameters", params, flush=True)
    write_csv("tuning.csv", scores)
    (OUT/"params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    rows = []
    for case, (mode, cfg) in SCENARIOS.items():
        records = {method: [] for method in METHODS}
        for seed in range(100, 150):
            truth, packets = generate(motion_for(mode, seed), cfg, seed)
            for method in METHODS:
                est = replay(packets, method, params[method], True)
                e = errors(truth, est)
                gap = recovery(e, packets, cfg) if cfg.blackout_ms else None
                records[method].append((e, est[:, 2:], gap))
        for method in METHODS:
            for warm in [True, False]:
                rows.append(summarize(case, method, records[method], warm))
        print(case, asdict(cfg), flush=True)
    write_csv("summary.csv", rows)
    demo(params)


if __name__ == "__main__":
    main()
