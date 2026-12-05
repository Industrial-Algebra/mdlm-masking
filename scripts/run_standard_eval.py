#!/usr/bin/env python3
"""Run standardized lm-evaluation-harness benchmarks on an MDLM checkpoint.

Scores the five target benchmarks via masked-span pseudo-likelihood
(see mdlm_lm_eval_model.py):

    arc_challenge, hellaswag, winogrande, lambada_standard, mmlu

Writes a JSON results file with per-task accuracy (acc, acc_norm) and a
human-readable summary table on stdout.

Example (smoke test, 20 examples/task):
    python3 scripts/run_standard_eval.py \
        --checkpoint artifacts/generated/mdlm-bayes-bidir-1.5b-100k \
        --tasks arc_challenge,winogrande \
        --limit 20 --bootstrap-iters 0 \
        --output reports/std-eval-smoke.json

Full run:
    python3 scripts/run_standard_eval.py \
        --checkpoint artifacts/generated/mdlm-bayes-bidir-1.5b-100k \
        --label gated-bidir-100k \
        --output reports/std-eval-gated.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# allow importing the sibling wrapper module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lm_eval

from mdlm_lm_eval_model import MDLMEvalLM  # noqa: E402


def _format_table(primary: dict) -> str:
    """Render a compact task x metric table from extracted primary metrics."""
    cols = sorted({m for metrics in primary.values() for m in metrics})
    if not cols:
        return "(no metrics)"
    header = f"{'task':<28} " + " ".join(f"{c:>12}" for c in cols)
    lines = [header, "-" * len(header)]
    for task in sorted(primary):
        row = f"{task:<28} "
        for c in cols:
            v = primary[task].get(c, None)
            row += f"{v:>12.4f}" if isinstance(v, (int, float)) else f"{'-':>12}"
        lines.append(row)
    return "\n".join(lines)

DEFAULT_TASKS = "arc_challenge,hellaswag,winogrande,lambada_standard,mmlu"


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="path to MDLM checkpoint dir")
    ap.add_argument("--tasks", default=DEFAULT_TASKS, help="comma-separated lm-eval task names")
    ap.add_argument("--limit", type=int, default=None, help="cap examples per task (smoke testing)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--causal", action="store_true", help="PL mode: score with causal (not bidirectional) attention")
    ap.add_argument("--scoring", default="pl", choices=["pl", "ar"],
                    help="scoring mode: pl=masked-span pseudo-likelihood (default), ar=true autoregressive loglikelihood (proper MC scorer)")
    ap.add_argument("--bootstrap-iters", type=int, default=1000, help="bootstrap CIs (0 = skip)")
    ap.add_argument("--label", default=None, help="human label for this checkpoint")
    ap.add_argument("--output", required=True, help="path to write JSON results")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    label = args.label or os.path.basename(os.path.normpath(args.checkpoint))

    print(f"[run_standard_eval] checkpoint = {args.checkpoint}", flush=True)
    print(f"[run_standard_eval] label      = {label}", flush=True)
    print(f"[run_standard_eval] tasks      = {tasks}", flush=True)
    print(f"[run_standard_eval] limit      = {args.limit}", flush=True)

    model = MDLMEvalLM(
        args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        bidirectional=not args.causal,
        scoring=args.scoring,
    )
    print(f"[run_standard_eval] model loaded on {model.device} "
          f"(mask_token_id={model.mask_token_id}, scoring={args.scoring}, "
          f"bidirectional={model.bidirectional})", flush=True)

    t0 = time.time()
    results = lm_eval.simple_evaluate(
        model=model,
        tasks=tasks,
        limit=args.limit,
        batch_size=args.batch_size,
        bootstrap_iters=args.bootstrap_iters,
        log_samples=False,
    )
    elapsed = time.time() - t0

    # simple_evaluate returns a dict ({"results": {task: {metric: value}}}) in
    # 0.4.x; older/other builds return an object with a .results attribute.
    if isinstance(results, dict):
        raw = results.get("results", {}) or {}
    else:
        raw = getattr(results, "results", None) or {}
    clean: dict[str, dict[str, float]] = {}
    primary: dict[str, dict[str, float]] = {}
    for task, metrics in raw.items():
        entry = {k: _to_float(v) for k, v in metrics.items()}
        clean[task] = entry
        # pull the headline accuracies (+ their bootstrap stderr) for comparison
        prim = {}
        for key, val in entry.items():
            base = key.split(",")[0]
            if base in ("acc", "acc_norm", "acc_emb_norm", "perplexity", "bits_per_byte") or base.endswith("_stderr"):
                prim[base] = val
        primary[task] = prim

    payload = {
        "checkpoint": args.checkpoint,
        "label": label,
        "tasks": tasks,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "scoring": args.scoring,
        "bidirectional": model.bidirectional,
        "bootstrap_iters": args.bootstrap_iters,
        "denoise_accuracy": model.denoise_accuracy(),
        "elapsed_sec": round(elapsed, 1),
        "primary_metrics": primary,
        "all_metrics": clean,
    }

    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    print("\n" + _format_table(primary), flush=True)
    da = model.denoise_accuracy()
    if da is not None:
        kind = "masked-token (PL)" if args.scoring == "pl" else "next-token (AR)"
        print(f"[run_standard_eval] token-prediction accuracy: {da:.4f}  [{kind}]", flush=True)
    print(f"\n[run_standard_eval] wrote {out_path} (elapsed {elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
