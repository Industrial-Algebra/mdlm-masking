#!/usr/bin/env python3
"""Settings grid for metric C: how do --max-new-tokens and --num-steps affect the score?

Runs the real sampler + scorer (subprocess, production path) for every configuration and
writes reports/generative-grid.json. Establishes (a) which settings reproduce the v2
record, (b) that the score is flat over num-steps 8/16/32 and max-new-tokens 3/4/8, and
(c) that the sampler's DEFAULT budget of 64 changes the result.

Usage: python scripts/generative_grid.py [--cell gated] [--dtype bf16]
                                         [--max-new-tokens 3 4 8 16 64] [--num-steps 8 16 32]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = os.path.join(ROOT, "examples", "datasets", "eval", "factual-gold.jsonl")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{' '.join(cmd)}\n{r.stderr[-2000:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", default="gated")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--max-new-tokens", type=int, nargs="+", default=[3, 4, 8, 16, 64])
    ap.add_argument("--num-steps", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--output", default=os.path.join(ROOT, "reports", "generative-grid.json"))
    a = ap.parse_args()
    ckpt = os.path.join(ROOT, "artifacts", "generated", f"ablation-{a.cell}-bidir-1.5b", "checkpoint")
    out_path = a.output
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    key = f"{a.cell}/{a.dtype}"
    out.setdefault("generated", dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    out.setdefault("prompts", os.path.relpath(PROMPTS, ROOT))
    out[key] = {}
    with tempfile.TemporaryDirectory() as td:
        for mnt in a.max_new_tokens:
            for ns in a.num_steps:
                gen = os.path.join(td, "gen.json")
                score = os.path.join(td, "score.json")
                run([sys.executable, os.path.join(ROOT, "scripts", "mdlm_sampler.py"), "--checkpoint", ckpt,
                     "--prompts-file", PROMPTS, "--max-new-tokens", str(mnt), "--num-steps", str(ns),
                     "--dtype", a.dtype, "--output", gen])
                run([sys.executable, os.path.join(ROOT, "scripts", "score_generative.py"), "--prompts", PROMPTS,
                     "--gated", gen, "--uniform", gen, "--no-oracle", "--output", score])
                s = json.load(open(score))["gated"]
                rec = {k: s.get(k) for k in ("gold_match", "collapse", "other", "mean_tokens")}
                out[key][f"max-new-tokens={mnt},num-steps={ns}"] = rec
                print(f"[{key}] max-new-tokens={mnt:2d} num-steps={ns:2d} -> gold {rec['gold_match']:.3f} "
                      f"collapse {rec['collapse']:.3f} other {rec['other']:.3f} mean_tokens {rec['mean_tokens']}", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
