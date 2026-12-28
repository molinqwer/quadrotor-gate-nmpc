"""Fixed-time online tracker vs the same tracker plus causal arrival selection."""
import csv
import io
from contextlib import closing, redirect_stdout
from pathlib import Path

import numpy as np

from compare_online import cases
from run_gate import Run, options, state
from gate_scene import POINTS


def scenarios():
    yield from cases()
    for i in range(12):
        yield "stress", ["--hz", ".75", "--phase", str(7.5+30*i), "--seed", str(600+i)]
    for i in range(12):
        yield "validation", ["--hz", ".67", "--phase", str(19+30*i), "--seed", str(700+i)]


def flight(group, spec, timing, *, policy_details=False):
    args = options(["--headless", "--fly", "--online", *spec] + (["--timing"] if timing else []))
    peak_n, min_speed = 0., np.inf
    lower = upper = 0
    with redirect_stdout(io.StringIO()), closing(Run(args)) as run:
        while not run.done:
            run.advance()
            peak_n = max(peak_n, run.command.max())
            lower += int(run.command.min() < .001)
            upper += int(run.command.max() > 12.999)
            if 3300 <= run.scene.ms <= 3400:
                min_speed = min(min_speed, np.linalg.norm(state(run.scene.data)[3:6]))
        score = run.course
        selector = run.timing
        finish = state(run.scene.data)
        obs = {i: (t, dy) for i, t, dy in score.events}
        reached = run.scene.ms == run.limit
        def margin(x):
            return round(x*100, 4) if np.isfinite(x) else None
        result = dict(group=group, seed=args.seed, phase_deg=args.phase, hz=args.hz,
                    method="timing" if timing else "online",
                    decision=selector.reason if selector else "fixed time",
                    shift_ms=selector.shift_ms if selector else 0, target_ms=run.plan.gate_ms,
                    g2_actual_ms=round(obs[2][0]*1000, 3) if 2 in obs else None,
                    g2_offset_cm=margin(obs[2][1]) if 2 in obs else None,
                    g1_margin_cm=margin(score.margins[0]), g2_margin_cm=margin(score.margins[1]),
                    g3_margin_cm=margin(score.margins[2]), clear=int(score.clear),
                    contact=int(score.contact is not None),
                    finish_error_cm=margin(np.linalg.norm(finish[:3]-POINTS[-1])) if reached else None,
                    finish_speed_mps=round(float(np.linalg.norm(finish[3:6])), 6) if reached else None,
                    peak_motor_n=round(float(peak_n), 4), min_speed_3300_3400=round(float(min_speed), 4),
                    lower_ticks=lower, upper_ticks=upper,
                    decision_ms=round(run.decision_ms, 4) if run.decision_ms is not None else None,
                    peak_lateral_ms=round(max(run.plan_ms, default=0.), 4))
        if policy_details:
            result.update(method="ppo" if run.actor else "rule",
                          decisions=len(run.actor.calls) if run.actor else 0,
                          applied=len(run.plan.history), verified=int(bool(selector.scores)))
        return result


def main():
    rows = []
    for group, spec in scenarios():
        before, after = [flight(group, spec, choice) for choice in (False, True)]
        print(group, after["seed"], after["decision"], after["shift_ms"],
              before["g2_margin_cm"], after["g2_margin_cm"], "contact", after["contact"], flush=True)
        rows.extend([before, after])
    with Path(__file__).with_name("timing_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for group in dict.fromkeys(r["group"] for r in rows):
        for method in ("online", "timing"):
            part = [r for r in rows if r["group"] == group and r["method"] == method]
            margins = [r["g2_margin_cm"] for r in part if r["g2_margin_cm"] is not None]
            print(group, method, "clear", sum(r["clear"] for r in part), "/", len(part),
                  "contact", sum(r["contact"] for r in part),
                  "median cm", round(float(np.median(margins)), 2) if margins else "-")


if __name__ == "__main__":
    main()
