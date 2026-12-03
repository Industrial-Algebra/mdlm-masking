#!/usr/bin/env python3
"""Gated-vs-uniform significance comparison from lm-eval bootstrap stderrs.

Reads two AR (or PL) reports produced by run_standard_eval.py and, for each
benchmark, reports the point estimate +/- bootstrap standard error for each
cell, the gated-uniform difference, and a two-sample z-score

    z = (gate - unif) / sqrt(se_gate^2 + se_unif^2)

so |z| < 2 is conventionally "within noise" and |z| >= 2 is "significant".
The bootstrap stderrs come straight from lm-eval's metric aggregation (no
log_samples / re-run needed -- they are already in all_metrics as *_stderr).

Writes reports/ablation-significance.json and prints a table.

Usage:
    python3 scripts/compare_ablation_significance.py \
        --gated   reports/ablation-eval-ar-gated.json \
        --uniform reports/ablation-eval-ar-uniform.json \
        --output  reports/ablation-significance-ar.json
"""
from __future__ import annotations

import argparse
import json
import math


def get(am: dict, task: str, metric: str):
    """Return (value, stderr) for a task/metric from all_metrics, or (None,None)."""
    m = am.get(task, {})
    val = m.get(f"{metric},none")
    se = m.get(f"{metric}_stderr,none")
    return (float(val) if val is not None else None,
            float(se) if se is not None else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gated", required=True)
    ap.add_argument("--uniform", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    g = json.load(open(args.gated))
    u = json.load(open(args.uniform))
    ag, au = g["all_metrics"], u["all_metrics"]

    # headline benchmark -> metric(s) to test
    tests = [
        ("arc_challenge", "acc"), ("arc_challenge", "acc_norm"),
        ("hellaswag", "acc"), ("hellaswag", "acc_norm"),
        ("winogrande", "acc"),
        ("lambada_standard", "acc"), ("lambada_standard", "perplexity"),
        ("mmlu", "acc"),
    ]

    rows = []
    for task, metric in tests:
        if task not in ag or task not in au:
            continue
        gv, gse = get(ag, task, metric)
        uv, use = get(au, task, metric)
        if gv is None or uv is None:
            continue
        diff = gv - uv
        if gse is not None and use is not None and (gse + use) > 0:
            z = diff / math.sqrt(gse ** 2 + use ** 2)
        else:
            z = None
        rows.append({"task": task, "metric": metric,
                     "gated": gv, "gated_se": gse,
                     "uniform": uv, "uniform_se": use,
                     "diff": diff, "z": z,
                     "within_noise": (abs(z) < 2.0) if z is not None else None})

    print(f"\n=== Gated vs Uniform significance ({g.get('scoring','?')} scoring) ===")
    print(f"{'task':<20} {'metric':<10} {'gated':>10} {'uniform':>10} "
          f"{'diff':>9} {'z':>7}  verdict")
    print("-" * 78)
    for r in rows:
        gz = f"{r['z']:+.2f}" if r["z"] is not None else "  n/a"
        verdict = "within noise" if r["within_noise"] else "SIGNIFICANT"
        print(f"{r['task']:<20} {r['metric']:<10} {r['gated']:>10.4f} "
              f"{r['uniform']:>10.4f} {r['diff']:+9.4f} {gz:>7}  {verdict}")

    out = {"scoring": g.get("scoring"), "rows": rows,
           "convention": "|z| < 2 => within noise; |z| >= 2 => significant"}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
