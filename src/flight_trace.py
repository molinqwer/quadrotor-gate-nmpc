"""Log a complete 200 Hz feedback trace for the README figures."""
import argparse
import csv
from contextlib import closing
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_gate import Run, options, state
from gate_run import FINISH, WINDOWS, effort, schedule, spline


def record():
    args = options(["--headless", "--fly", "--ppo", "--mode", "random", "--seed", "8030"])
    rows = []
    with closing(Run(args)) as run:
        while not run.done:
            scene = run.scene
            ms = scene.ms
            pos = state(scene.data)[:3].copy()
            estimate = run.tracker.query(ms)
            gate = float(scene.center[1])
            # advance() replans and solves at ms, applying the previous command for 5 ms.
            run.advance()
            ref = run.ref[ms, :3]
            row = dict(ms=ms, gate_y=gate, kf_y=estimate.y if estimate else np.nan,
                       kf_v=estimate.vy if estimate else np.nan, gate_target=run.plan.target,
                       error_m=np.linalg.norm(pos-ref), solver_ms=run.controller.cost.value*1000)
            row.update(zip(("x", "y", "z"), pos))
            row.update(zip(("ref_x", "ref_y", "ref_z"), ref))
            row.update(zip(("u1", "u2", "u3", "u4"), run.command))
            rows.append(row)
        if not run.course.clear or len(rows) != 1800:
            raise RuntimeError("Incomplete nominal flight")
    return rows


def plot(rows, dest):
    data = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    t = data["ms"]/1000
    error = 100*data["error_m"]
    times = schedule()
    nominal = spline(times)(np.minimum(t, FINISH))
    print("Crossing schedule (s)", times, "jerk cost, midpoint / optimized:",
          effort(WINDOWS.mean(axis=1)), effort(times))
    print("3D RMSE / peak (cm)", np.sqrt(np.mean(error**2)), error.max())
    print("acados time_tot p50/p95/p99/max (ms)", np.percentile(data["solver_ms"], [50,95,99,100]))
    print("command range (N)", np.min([data[f"u{i}"] for i in range(1,5)]),
          np.max([data[f"u{i}"] for i in range(1,5)]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), layout="constrained")
    blue, red, gray = "#006397", "#b84c17", "#64748b"
    for ax, title, unit in zip(axes.flat,
            ["G2 tracking", "Lateral trajectory", "Position tracking error", "Rotor thrust commands"],
            ["Gate Y (m)", "Vehicle Y (m)", "3D error (cm)", "Thrust (N)"]):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=9)
        ax.set(xlabel="Time (s)", ylabel=unit, xlim=(0,9))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e8f0")
        ax.set_axisbelow(True)
        ax.axvline(times[1], color="#8294a6", lw=1, ls=":")
    a,b,c,d = axes.flat
    a.set_xlim(2.65,4.25)
    a.plot(t,data["gate_y"],color=gray, lw=2.8, label="Truth")
    a.plot(t,data["kf_y"],color=blue, lw=1.6, label="KF")
    a.step(t,data["gate_target"],where="post",color=red, lw=1.6, label="G2 target")
    b.plot(t,nominal[:,1],ls="--",color=gray,label="Initial plan")
    b.plot(t,data["ref_y"],color=red,lw=2.8,label="Replanned")
    b.plot(t,data["y"],color=blue,lw=1.3,label="Flown")
    c.plot(t,error,color=blue,lw=1.4)
    c.set_ylim(bottom=0)
    for i, color in enumerate([blue,red,"#018264","#8057a8"],1):
        d.plot(t,data[f"u{i}"],lw=1,color=color,label=f"F{i}")
    d.set_ylim(-.2,13.4)
    for ax in (a,b,d):
        ax.legend(frameon=False,ncol=4,fontsize=9,loc="upper center")
        if ax is not d:
            lo,hi=ax.get_ylim()
            ax.set_ylim(lo,hi+.22*(hi-lo))
    fig.savefig(dest,dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / ".cache" / "trace")
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    rows = record()
    with (folder/"flight_8030.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if np.isfinite(v) else "" for k,v in row.items()})
    plot(rows, folder/"flight_8030.png")
