"""Compare G2 envelope clearance along the crossing, sampled at the physics rate."""
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dynamic_gate import Course, clearance
from run_gate import Run, options


class Trace(Course):
    def __init__(self, scene):
        super().__init__(scene)
        self.samples = []

    def observe(self, scene):
        super().observe(scene)
        # Course.prev now holds the COM at the end of this physics tick.
        gap = clearance(self.prev, scene.center)
        if np.isfinite(gap):
            self.samples.append((scene.ms, 100 * gap))


def cross(seed, use_policy):
    args = ["--headless", "--fly", "--mode", "random", "--seed", str(seed)]
    args.append("--ppo" if use_policy else "--timing")
    with redirect_stdout(StringIO()), closing(Run(options(args))) as run:
        run.course = trace = Trace(run.scene)
        while not run.done:
            run.advance()
        t_ms = 1000 * next(t for gate, t, _ in trace.events if gate == 2)
        times, margins = np.array(trace.samples).T
        np.testing.assert_allclose(margins.min(), trace.margins[1] * 100)
        return times - t_ms, margins, trace.contact is not None


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.55), sharey=True)
    for ax, seed in zip(axes, (8030, 20081)):
        ax.set_title(f"Seed {seed}", loc="left", weight="bold", pad=12)
        ax.axvline(0, color="#798796", lw=1, ls=":")
        ax.axhline(0, color="#798796", lw=1)
        ax.axhspan(-20, 0, color="#fff4ef")
        ax.grid(axis="y", color="#dfe4e9", linewidth=.6)
        ax.set_axisbelow(True)
        for policy, label, color in [(False, "Rule", "#b84c17"), (True, "PPO", "#006397")]:
            t, margin, contact = cross(seed, policy)
            i = margin.argmin()
            print(seed, label, "at plane / min (cm), time of min (ms), contact:",
                  round(np.interp(0, t, margin), 2), round(margin[i], 2), round(t[i], 1), contact)
            ax.plot(t, margin, lw=2.2, label=label, color=color)
            ax.scatter(t[i], margin[i], color=color, s=26, zorder=4)
            ax.annotate(f"{margin[i]:+.1f}", (t[i], margin[i]), xytext=(7, 0),
                        textcoords="offset points", ha="left", va="center", color=color, weight="bold")
        ax.set(xlim=(-320, 410), ylim=(-20, 50), xlabel="Time relative to G2 crossing (ms)")
        ax.set_xticks([-300, -150, 0, 150, 300])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b8c3cd")
    axes[0].set_ylabel("Clearance (cm)")
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=2)
    fig.tight_layout(pad=1.1)
    fig.savefig(Path(__file__).resolve().parents[1] / "docs" / "clearance.png", dpi=150)


if __name__ == "__main__":
    plot()
