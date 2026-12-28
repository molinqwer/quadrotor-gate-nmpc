"""Paired headless flights. Same motion and sensor seed, different reference."""
import csv
from contextlib import closing, redirect_stdout
import io
from pathlib import Path

import numpy as np

from run_gate import Run, options, state
from gate_scene import POINTS


def cases():
    yield "static", ["--mode", "static"]
    yield "demo", []
    for i in range(12):
        yield "sine", ["--phase", str(15+30*i), "--seed", str(200+i)]
        yield "random", ["--mode", "random", "--seed", str(300+i)]
    for i in range(4):
        yield "fast", ["--hz", ".6", "--phase", str(90*i), "--seed", str(400+i)]
    for i in range(8):
        yield "fast_new", ["--hz", ".6", "--phase", str(22.5+45*i), "--seed", str(500+i)]


def trial(group, spec, online):
    args = options(["--headless", "--fly", *spec] + (["--online"] if online else []))
    with redirect_stdout(io.StringIO()), closing(Run(args)) as r:
        while not r.done:
            r.advance()
        score = r.course
        cross = next((e for e in score.events if e[0] == 2), None)
        end = state(r.scene.data)
        error = np.linalg.norm(end[:3]-POINTS[-1]) if r.scene.ms == 9000 else None
        return dict(group=group, seed=args.seed, phase_deg=args.phase, hz=args.hz,
                    method="online" if online else "fixed", clear=int(score.clear),
                    contact=int(score.contact is not None), t_end_s=r.scene.ms*.001,
                    g2_t_s=cross[1] if cross else None,
                    g2_dy_cm=100*cross[2] if cross else None,
                    g2_margin_cm=100*score.margins[1] if np.isfinite(score.margins[1]) else None,
                    finish_error_cm=100*error if error is not None else None,
                    replans=len(r.plan_ms), periodic=r.plan.periodic_updates if r.plan else 0,
                    peak_plan_ms=max(r.plan_ms, default=0))


def main():
    results = []
    for group, spec in cases():
        pair = [trial(group, spec, online) for online in (False, True)]
        results.extend(pair)
        print(group, pair[0]["seed"], "G2 margins cm",
              *(round(row["g2_margin_cm"], 2) if row["g2_margin_cm"] is not None else "-"
                for row in pair), flush=True)
    out = Path(__file__).with_name("online_results.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for group in dict.fromkeys(row["group"] for row in results):
        for method in ("fixed", "online"):
            rows = [r for r in results if r["group"] == group and r["method"] == method]
            margins = [r["g2_margin_cm"] for r in rows if r["g2_margin_cm"] is not None]
            print(group, method, "clear", sum(r["clear"] for r in rows), "/", len(rows),
                  "contact", sum(r["contact"] for r in rows),
                  "median margin cm", round(float(np.median(margins)), 2) if margins else "-")


if __name__ == "__main__":
    main()
