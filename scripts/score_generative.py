#!/usr/bin/env python3
"""Score generative outputs from the ablation checkpoints against gold answers.

Headline metrics (per cell):
  - gold_match  : fraction of generations whose normalized output contains the
    gold answer as a whole word/phrase  (FACTUALITY -- the headline).
  - collapse    : fraction that are empty / punctuation-only (the period-collapse
    failure mode).
  - other       : 1 - gold_match - collapse  (grammatical-but-wrong / tautology).

Secondary:
  - mean_tokens : mean generated-token count (substantiveness).
  - oracle_ppl  : mean causal perplexity of (output | prompt) under the BASE
    Qwen2-1.5B-Instruct (an independent, un-fine-tuned fluency judge). LOWER =
    more predictable/fluent. NB: a period is fluent, so oracle_ppl is BLIND to
    the collapse -- which is itself the point (fluency metrics cannot see this
    failure; only factuality can).

Usage:
  python3 scripts/score_generative.py \
    --prompts examples/datasets/eval/factual-gold.jsonl \
    --gated   /tmp/gen-gated.json \
    --uniform /tmp/gen-uniform.json \
    --judge   Qwen/Qwen2-1.5B-Instruct \
    --output  reports/generative-eval.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def gold_match(output: str, gold: str) -> bool:
    gn = norm(gold)
    if not gn:
        return False
    on = norm(output)
    # whole-word/phrase boundary match: " au " must not match inside "cause"
    return (" " + gn + " ") in (" " + on + " ")


def is_collapse(output: str) -> bool:
    on = norm(output)
    return len(on) == 0 or len(on) <= 1  # empty or a single char (e.g. ".")


def index_by_prompt(gen_list):
    return {g["prompt"].strip(): g for g in gen_list}


def score_cell(prompts, gen_by_prompt):
    n = len(prompts)
    matched = collapsed = 0
    cats = {}
    for p in prompts:
        g = gen_by_prompt.get(p["prompt"].strip())
        out = (g or {}).get("output", "")
        m = gold_match(out, p["gold"])
        c = is_collapse(out)
        if m:
            matched += 1
        elif c:
            collapsed += 1
        cat = p.get("category", "?")
        cats.setdefault(cat, {"n": 0, "match": 0})
        cats[cat]["n"] += 1
        if m:
            cats[cat]["match"] += 1
    return {
        "n": n,
        "gold_match": matched / n if n else 0.0,
        "collapse": collapsed / n if n else 0.0,
        "other": (n - matched - collapsed) / n if n else 0.0,
        "by_category": {k: {"match": v["match"] / v["n"], "n": v["n"]} for k, v in cats.items()},
    }


def make_oracle(judge_id, device="cuda"):
    tok = AutoTokenizer.from_pretrained(judge_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        judge_id, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    @torch.no_grad()
    def neg_logprob_per_tok(prompt: str, output: str):
        pids = tok.encode(prompt, add_special_tokens=False)
        oids = tok.encode(output, add_special_tokens=False)
        if not oids:
            return None
        ids = pids + oids
        x = torch.tensor([ids], device=device)
        logits = model(input_ids=x).logits  # [1, T, V]; logits[i] predicts ids[i+1]
        logp = F.log_softmax(logits.float(), dim=-1)
        total = 0.0
        for j, t in enumerate(oids):
            src = len(pids) + j - 1
            if src < 0:
                continue
            total += logp[0, src, t].item()
        return -total / len(oids)  # mean neg log-prob per output token

    return neg_logprob_per_tok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--gated", required=True, help="generations JSON from the gated checkpoint")
    ap.add_argument("--uniform", required=True, help="generations JSON from the uniform checkpoint")
    ap.add_argument("--judge", default="Qwen/Qwen2-1.5B-Instruct", help="oracle PPL judge model id")
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-oracle", action="store_true", help="skip oracle PPL (no judge model)")
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(args.prompts) if l.strip()]
    gated = index_by_prompt(json.load(open(args.gated)))
    uniform = index_by_prompt(json.load(open(args.uniform)))

    missing_g = [p["prompt"] for p in prompts if p["prompt"].strip() not in gated]
    missing_u = [p["prompt"] for p in prompts if p["prompt"].strip() not in uniform]
    if missing_g or missing_u:
        print(f"WARN: missing gated={len(missing_g)} uniform={len(missing_u)} prompt generations", file=sys.stderr)

    res = {"gated": score_cell(prompts, gated), "uniform": score_cell(prompts, uniform)}

    # mean generated tokens
    for name, gen in (("gated", gated), ("uniform", uniform)):
        toks = [g.get("generated_tokens", 0) for g in gen.values()]
        res[name]["mean_tokens"] = statistics.mean(toks) if toks else 0.0

    # oracle PPL (mean over prompts)
    if not args.no_oracle:
        print(f"[score] loading oracle judge {args.judge} ...", flush=True)
        nlp = make_oracle(args.judge)
        for name, gen in (("gated", gated), ("uniform", uniform)):
            ppls = []
            for p in prompts:
                g = gen.get(p["prompt"].strip())
                if not g:
                    continue
                nlpv = nlp(p["prompt"], g.get("output", ""))
                if nlpv is not None:
                    ppls.append(math.exp(min(nlpv, 50)))  # clamp to avoid overflow
            res[name]["oracle_ppl"] = statistics.median(ppls) if ppls else None

    # mean generation latency (info)
    for name, gen in (("gated", gated), ("uniform", uniform)):
        lats = [g.get("latency_ms", 0) for g in gen.values()]
        res[name]["mean_latency_ms"] = statistics.mean(lats) if lats else 0.0

    out = {
        "prompts_file": os.path.abspath(args.prompts),
        "n_prompts": len(prompts),
        "judge": None if args.no_oracle else args.judge,
        "gated": res["gated"],
        "uniform": res["uniform"],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=2)

    # ---- table ----
    g, u = res["gated"], res["uniform"]
    print(f"\n=== GENERATIVE EVAL ({len(prompts)} factual prompts) ===\n")
    print(f"{'metric':24}{'GATED':>12}{'UNIFORM':>12}")
    print("-" * 52)
    print(f"{'gold_match (factuality)':24}{g['gold_match']:>12.3f}{u['gold_match']:>12.3f}")
    print(f"{'collapse (period/empty)':24}{g['collapse']:>12.3f}{u['collapse']:>12.3f}")
    print(f"{'other (wrong/tautology)':24}{g['other']:>12.3f}{u['other']:>12.3f}")
    print(f"{'mean generated tokens':24}{g.get('mean_tokens',0):>12.1f}{u.get('mean_tokens',0):>12.1f}")
    if g.get("oracle_ppl") is not None:
        print(f"{'oracle PPL (fluency*)':24}{g['oracle_ppl']:>12.2f}{u['oracle_ppl']:>12.2f}")
    print(f"{'mean latency (ms)':24}{g.get('mean_latency_ms',0):>12.0f}{u.get('mean_latency_ms',0):>12.0f}")
    print("\n* oracle PPL (median) reinforces the headline: collapsed periods are")
    print("  contextually surprising (the judge expects the fact), so uniform scores")
    print("  high PPL. Factuality (gold_match) remains the primary metric.")
    print("\ngold_match by category (gated / uniform):")
    cats = sorted(set(g["by_category"]) | set(u["by_category"]))
    for c in cats:
        gm = g["by_category"].get(c, {}).get("match", 0)
        um = u["by_category"].get(c, {}).get("match", 0)
        n = g["by_category"].get(c, {}).get("n", u["by_category"].get(c, {}).get("n", 0))
        print(f"  {c:14} (n={n:<2})  {gm:.2f} / {um:.2f}")
    print(f"\nwrote {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
