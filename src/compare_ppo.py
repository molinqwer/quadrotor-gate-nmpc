"""Paired, unseen gate episodes in MuJoCo. This script never updates the actor."""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import numpy as np

from compare_timing import flight
from rl_policy import WEIGHTS


def cases():
    for i in range(60):
        yield "random", ["--mode", "random", "--seed", str(8000+i)]
    for j, hz in enumerate((.3, .6, .77)):
        for i in range(20):
            yield f"sine-{hz}", ["--hz", str(hz), "--phase", str(4.5+18*i),
                                  "--seed", str(9000+100*j+i)]


def pair(case):
    group, spec = case
    return [flight(group, spec+extra, True, policy_details=True)
            for extra in ([], ["--ppo"])]


def summarize(rows):
    for group in ["all", "random", "sine", "sine-0.3", "sine-0.6", "sine-0.77"]:
        for method in ["rule", "ppo"]:
            subset = [x for x in rows if (group=="all" or x["group"].startswith(group))
                      and x["method"]==method]
            m = [x["g2_margin_cm"] for x in subset if x["g2_margin_cm"] is not None]
            if not m:
                continue
            print(group, method, "clear", sum(x["clear"] for x in subset), "/", len(subset),
                  "contacts", sum(x["contact"] for x in subset),
                  "mean / median / P05 G2 cm", np.round([np.mean(m),np.median(m),np.percentile(m,5)],2))
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    if not all(a["method"]=="rule" and b["method"]=="ppo"
               and (a["group"], a["seed"]) == (b["group"], b["seed"]) for a,b in pairs):
        raise ValueError("Paired evaluation requires matching rule / PPO scenarios")
    print("Changed timing", sum(a["shift_ms"] != b["shift_ms"] for a,b in pairs),
          "| gained / lost clear", sum(a["clear"] < b["clear"] for a,b in pairs),
          sum(a["clear"] > b["clear"] for a,b in pairs))
    d = np.array([float(b["g2_margin_cm"])-float(a["g2_margin_cm"]) for a,b in pairs
                  if a["g2_margin_cm"] not in (None, "") and b["g2_margin_cm"] not in (None, "")])
    if len(d):
        print("G2 margin increased / equal / decreased", (d>0).sum(), (d==0).sum(), (d<0).sum())
        if all(a["group"]=="random" for a,b in pairs):
            means = np.random.default_rng(817).choice(d, size=(10000,len(d))).mean(axis=1)
            print("Paired mean change in cm, bootstrap 95% interval",
                  np.round([d.mean(), *np.percentile(means,[2.5,97.5])], 2))


def main(workers, random_check):
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    scenarios = cases() if not random_check else (
        ("random", ["--mode", "random", "--seed", str(seed)]) for seed in range(20000,20200))
    rows = []
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for i, results in enumerate((pool.map if pool else map)(pair, scenarios)):
            for row in results:
                row["actor_sha256"] = digest if row["method"] == "ppo" else ""
            rows.extend(results)
            if i % 10 == 9:
                print(i+1, "pairs completed", flush=True)
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Policy changed during evaluation")
    filename = "random_check.csv" if random_check else "flights.csv"
    output = WEIGHTS.parent / "rerun"
    output.mkdir(exist_ok=True)
    with (output / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--random-check", action="store_true")
    args = parser.parse_args()
    main(args.workers, args.random_check)
