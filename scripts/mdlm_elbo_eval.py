#!/usr/bin/env python3
"""Conditional MDLM NELBO -- the diffusion-native likelihood (metric B).

Implements the schedule-invariant simplified NELBO of Sahoo et al. 2024
("Simple and Effective Masked Diffusion Language Models"), as presented in
Block Diffusion (Arriola et al., ICLR 2025, Suppl. B.3, Eq. 16-19):

    NELBO(cont | ctx) = E_{t~U(0,1)} E_M [ w(t) * sum_{i in M} CE_i(M) ]
    w(t) = -alpha'(t) / (1 - alpha(t))            (alpha(t) = P[token unmasked at time t])
    M    = random mask pattern: each cont token masked independently w.p. (1-alpha(t))

Context tokens are NEVER masked (the conditioned block x_{<b}); only continuation
tokens are diffused -- directly comparable to the AR continuation NLL (option D).
For a single-token continuation it reduces exactly to that token's masked CE.
NELBO >= NLL, so the reported PPL = exp(mean per-token NELBO) is an UPPER bound
on the true PPL.

SCHEDULE INVARIANCE IS A CORRECTNESS CHECK (Sahoo Suppl. E.1.1): the linear
schedule alpha=1-t and quadratic alpha=(1-t)^2 must agree within MC error.

DESIGN NOTES
------------
* Paired comparison: (t, mask) draws depend only on (seed, ex_idx, sample_idx)
  -- not the checkpoint -- so gated and uniform runs see identical noise.
* Variance: the diffusion ELBO is heavy-tailed; we cap the weight at w_cap =
  1/t_min (t_min=0.05), a mild documented reduction that biases the ABSOLUTE
  NELBO down a few percent but leaves the gated-uniform GAP essentially intact.
* CE at a masked position depends on the WHOLE mask pattern (more masks ->
  less context -> harder), so this is genuinely distinct from single-step PL.

Usage
-----
    python3 scripts/mdlm_elbo_eval.py \
        --checkpoint artifacts/generated/ablation-gated-bidir-1.5b/checkpoint \
        --label gated --samples 200 --output reports/elbo-gated.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mdlm_lm_eval_model import MDLMEvalLM  # noqa: E402

LN2 = math.log(2.0)


# ----------------------------------------------------------------- schedules
def alpha_linear(t):
    return 1.0 - t


def alpha_prime_linear(t):
    return -1.0


def alpha_quad(t):
    return (1.0 - t) ** 2


def alpha_prime_quad(t):
    return -2.0 * (1.0 - t)


SCHEDULES = {
    "linear": (alpha_linear, alpha_prime_linear),
    "quad": (alpha_quad, alpha_prime_quad),
}


def weight(alpha_f, ap_f, t, w_cap):
    a = alpha_f(t)
    denom = 1.0 - a
    if denom <= 1e-9:
        return w_cap
    return min(-ap_f(t) / denom, w_cap)


def mask_prob(alpha_f, t):
    return 1.0 - alpha_f(t)


# ------------------------------------------------------------- LAMBADA loader
def load_lambada(limit=None):
    cands = glob.glob(
        os.path.expanduser(
            "~/.cache/huggingface/hub/datasets--EleutherAI--lambada_openai/"
            "snapshots/*/default/test/*.parquet"
        )
    )
    rows = []
    if cands:
        import pyarrow.parquet as pq

        texts = pq.read_table(sorted(cands)[0]).column("text").to_pylist()
    else:
        from datasets import load_dataset

        texts = load_dataset("EleutherAI/lambada_openai", "default", split="test")["text"]
    for text in texts:
        text = text.rstrip()
        idx = text.rfind(" ")
        if idx < 0:
            continue
        rows.append((text[:idx], text[idx:]))
    return rows[:limit] if limit is not None else rows


def stable_seed(seed, ex_idx):
    h = hashlib.sha1(f"{seed}|{ex_idx}".encode()).digest()
    return int.from_bytes(h[:4], "big")


# ------------------------------------------------------------- ELBO per example
def elbo_for_example(model, whole_ids, n_ctx, mp_vec, w_vec, seed, ex_idx):
    """Conditional MDLM NELBO of continuation whole_ids[n_ctx:] given context.

    One batched forward over the S masked versions of this example.
    Returns (nelbo_cont, n_cont_tokens, n_masked_total).
    """
    L = len(whole_ids)
    max_length = model._max_length
    if L > max_length:
        drop = L - max_length
        whole_ids = whole_ids[drop:]
        n_ctx = max(0, n_ctx - drop)
        L = len(whole_ids)
    cont_positions = list(range(n_ctx, L))
    K = len(cont_positions)
    if K == 0:
        return (0.0, 0, 0)
    cont_ids = [whole_ids[p] for p in cont_positions]
    mask_id, pad_id = model.mask_token_id, model.pad_token_id
    device = model._device
    w_vec = w_vec.to(device)
    S = mp_vec.shape[0]
    T = L

    # deterministic mask draws (identical for gated & uniform)
    gen = torch.Generator(device="cpu").manual_seed(stable_seed(seed, ex_idx))
    draws = torch.rand(S, K, generator=gen)              # [S, K]
    mbool = draws < mp_vec.unsqueeze(1)                  # [S, K]

    input_ids = torch.full((S, T), pad_id, dtype=torch.long)
    base = torch.tensor(whole_ids, dtype=torch.long)
    input_ids[:, :L] = base.unsqueeze(0).expand(S, -1)   # [S, T]
    cont_pos_t = torch.tensor(cont_positions, dtype=torch.long)
    block = input_ids[:, cont_pos_t].clone()             # [S, K]
    block = torch.where(mbool, torch.full_like(block, mask_id), block)
    input_ids[:, cont_pos_t] = block

    attn2d = torch.zeros((S, T), dtype=torch.long)
    attn2d[:, :L] = 1
    input_ids = input_ids.to(device)
    attn2d = attn2d.to(device)

    logits = model._forward(input_ids, attn2d)           # [S, T, V]
    logp = F.log_softmax(logits.float(), dim=-1)

    cont_pos_d = cont_pos_t.to(device)
    cont_ids_t = torch.tensor(cont_ids, dtype=torch.long, device=device)
    gathered = logp[:, cont_pos_d, :]                    # [S, K, V]
    idx = cont_ids_t.unsqueeze(0).unsqueeze(2).expand(S, K, 1)
    true_logp = gathered.gather(2, idx).squeeze(2)       # [S, K]
    ce = (-true_logp).masked_fill(~mbool.to(device), 0.0)  # carry-over -> 0
    ce_sum = ce.sum(dim=1)                               # [S]
    nelbo_per_sample = w_vec * ce_sum                    # [S]
    return (float(nelbo_per_sample.mean().item()), K, int(mbool.sum().item()))


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--t-min", type=float, default=0.05, help="weight cap = 1/t_min")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-schedule", action="store_true", help="also run quad schedule (invariance check)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    w_cap = 1.0 / args.t_min
    schedules = ["linear", "quad"] if args.batch_schedule else ["linear"]

    print(f"[elbo] loading checkpoint {args.checkpoint}", flush=True)
    model = MDLMEvalLM(
        checkpoint=args.checkpoint, device=args.device, batch_size=1,
        scoring="pl", attn_implementation="sdpa",
    )
    print(f"[elbo] mask_token_id={model.mask_token_id} pad={model.pad_token_id} bidir={model.bidirectional}", flush=True)

    data = load_lambada(args.limit)
    print(f"[elbo] {len(data)} LAMBADA examples; samples={args.samples}; t_min={args.t_min} (w_cap={w_cap:.1f})", flush=True)

    encoded = []
    for ctx, cont in data:
        whole = model.tok_encode(ctx + cont)
        n_ctx = len(model.tok_encode(ctx))
        if n_ctx > len(whole):
            n_ctx = len(whole)
        encoded.append((whole, n_ctx))

    rng_t = random.Random(f"{args.seed}-tgrid")
    samples = [rng_t.random() for _ in range(args.samples)]

    results = {"checkpoint": args.checkpoint, "label": args.label, "samples": args.samples,
               "t_min": args.t_min, "w_cap": w_cap, "seed": args.seed, "n_examples": len(encoded),
               "schedules": {}}

    for sched in schedules:
        alpha_f, ap_f = SCHEDULES[sched]
        mp_vec = torch.tensor([mask_prob(alpha_f, t) for t in samples])      # [S]
        w_vec = torch.tensor([weight(alpha_f, ap_f, t, w_cap) for t in samples])  # [S]
        t0 = time.time()
        tot_nelbo = 0.0
        tot_tokens = 0
        tot_masked = 0
        per_tok = []
        for ex_idx, (whole, n_ctx) in enumerate(encoded):
            nelbo_cont, K, n_masked = elbo_for_example(model, whole, n_ctx, mp_vec, w_vec, args.seed, ex_idx)
            tot_nelbo += nelbo_cont
            tot_tokens += K
            tot_masked += n_masked
            if K > 0:
                per_tok.append(nelbo_cont / K)
            if (ex_idx + 1) % 500 == 0:
                print(f"  [{sched}] {ex_idx+1}/{len(encoded)} ({time.time()-t0:.0f}s)", flush=True)
        n = max(1, len(per_tok))
        mean_per_tok = tot_nelbo / max(1, tot_tokens)
        if n > 1:
            m = sum(per_tok) / n
            se = math.sqrt(sum((x - m) ** 2 for x in per_tok) / (n - 1) / n)
        else:
            se = float("nan")
        sched_res = {
            "mean_nelbo_per_token": mean_per_tok, "se": se,
            "bpc": mean_per_tok / LN2, "ppl": math.exp(min(mean_per_tok, 20.0)),
            "mean_nelbo_per_example": tot_nelbo / n,
            "total_tokens": tot_tokens, "total_masked": tot_masked,
            "mean_continuation_tokens": tot_tokens / n, "elapsed_sec": time.time() - t0,
        }
        results["schedules"][sched] = sched_res
        print(f"[{sched}] per-token NELBO = {mean_per_tok:.4f} (SE {se:.4f})  "
              f"bpc = {mean_per_tok/LN2:.4f}  PPL(ub) = {math.exp(min(mean_per_tok,20)):.3f}  "
              f"[{time.time()-t0:.0f}s]", flush=True)

    if args.batch_schedule:
        lin = results["schedules"]["linear"]["mean_nelbo_per_token"]
        quad = results["schedules"]["quad"]["mean_nelbo_per_token"]
        rel = abs(lin - quad) / max(lin, quad)
        results["schedule_invariance"] = {"linear": lin, "quad": quad,
                                          "rel_disagreement": rel, "ok": rel < 0.10}
        print(f"[invariance] linear={lin:.4f} quad={quad:.4f} rel={rel:.3%} -> "
              f"{'OK' if rel < 0.10 else 'CHECK (bug?)'}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[elbo] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
