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
For a single-token continuation the UNBIASED estimator's EXPECTATION is exactly that
token's masked CE. The NELBO itself is >= NLL. A finite-sample ESTIMATE of it is not a
certified bound: it is unbiased for the NELBO, with Monte-Carlo error (reported as
"se"), and can fall below the NLL on unlucky draws.

ESTIMATORS (read this before comparing to the v2 numbers)
---------------------------------------------------------
* unbiased (default): importance-sampled with a Beta(1/2,1) proposal
  (t = u^2, floored at 1e-12; density q(t) = 1/(2*sqrt(t)));
  multiplier = w(t)/q(t) = 2*sqrt(t)*w(t).  E[estimate] = NELBO; finite
  variance for bounded mask-pattern CE. Use this for new numbers.
* capped: the estimator behind the PUBLISHED v2 metric-B numbers
  (reports/elbo-{gated,uniform}.json: t_min=0.05, w_cap=20). It truncates
  w(t) at 1/t_min. Its bias is LOW and MODEL-DEPENDENT: for a single-token
  continuation exactly 2.5% of the NELBO; for K tokens about (mean single-masked
  CE)/40 per token -- in every case at most ~2.5% of the NELBO, assuming CE grows
  with co-masking. It is NOT an upper bound (the v2 paper's 'upper bound' label is
  an erratum), and the two cells' capped scores are NOT related to their NELBOs by
  a common factor: a comparison of capped scores can, in principle, reverse a
  small gap (it cannot reverse one larger than the sum of the two bias bounds).
  Also not schedule-invariant: under the cap the linear and quadratic schedules
  target different quantities. Kept ONLY to reproduce the v2 numbers.
  See scripts/test_mdlm_elbo_eval.py for the contract.

SCHEDULE INVARIANCE IS A CORRECTNESS CHECK (Sahoo Suppl. E.1.1): the linear
schedule alpha=1-t and quadratic alpha=(1-t)^2 must agree within MC error.

DESIGN NOTES
------------
* Paired comparison: (t, mask) draws depend only on (seed, ex_idx, sample_idx)
  -- not the checkpoint -- so gated and uniform runs see identical noise.
* Variance: the diffusion ELBO is heavy-tailed under t ~ U(0,1). The unbiased
  estimator tames the tail with its Beta(1/2,1) proposal; the legacy capped
  estimator truncated the weight instead (at the cost of the bias above).
* CE at a masked position depends on the WHOLE mask pattern (more masks ->
  less context -> harder), so this is genuinely distinct from single-step PL.

Usage
-----
    python3 scripts/mdlm_elbo_eval.py \
        --checkpoint artifacts/generated/ablation-gated-bidir-1.5b/checkpoint \
        --label gated --samples 200 --output reports/elbo-gated.json
    # reproduce a v2 number exactly: add --estimator capped --t-min 0.05 --samples 100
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

# mdlm_lm_eval_model pulls in lm-eval + transformers; import lazily so the
# estimator functions (and their tests) load without the eval stack.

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


def one_minus_alpha_linear(t):
    """1 - alpha(t) = t, written directly: 1.0 - (1.0 - t) loses t below ~1e-16."""
    return t


def one_minus_alpha_quad(t):
    """1 - (1 - t)^2 = t (2 - t), the numerically stable form."""
    return t * (2.0 - t)


# (alpha, alpha', 1 - alpha) -- the third is what the weight actually divides by
SCHEDULES = {
    "linear": (alpha_linear, alpha_prime_linear, one_minus_alpha_linear),
    "quad": (alpha_quad, alpha_prime_quad, one_minus_alpha_quad),
}

# Floor on sampled times so the weight 1/t stays finite (P(hit) ~ 2^-40 per draw).
MIN_T = 1e-12


def weight(alpha_f, ap_f, oma_f, t, w_cap):
    """NELBO weight w(t) = -alpha'(t) / (1 - alpha(t)); truncated at w_cap if given."""
    denom = oma_f(t)
    if denom <= 0.0:
        # t = 0 exactly: the true weight is infinite; a capped run caps it.
        return float("inf") if w_cap is None else w_cap
    w = -ap_f(t) / denom
    return min(w, w_cap) if w_cap is not None else w


def sample_times(u_draws, estimator):
    """Map uniform draws to sampling times -- the ONE production path (tests use it too).

    capped:   t = u                    (t ~ U(0,1))
    unbiased: t = max(u^2, MIN_T)      (Beta(1/2,1), floored)
    """
    if estimator == "capped":
        return list(u_draws)
    if estimator == "unbiased":
        return [max(u * u, MIN_T) for u in u_draws]
    raise ValueError(f"unknown estimator: {estimator!r}")


def draw_times(n, rng):
    """Unbiased-proposal times: n draws through sample_times."""
    return sample_times([rng.random() for _ in range(n)], "unbiased")


def example_time_grid(seed, ex_idx, samples, estimator):
    """The time grid for ONE example: systematic (stratified) draws from the estimator's
    proposal, jittered per example, mapped through sample_times.

    Drawn per example, never shared: a grid shared by every example contributes a common
    error that the across-example standard error cannot see (v2 drew 100 times once; for
    seed 1337 the shared linear grid put a constant-CE unbiased estimate at 0.940, a -6%
    error that the across-example SE reported as +-0.001). Stratified so that one
    example's integration error is O(1/samples) rather than O(1/sqrt(samples)).

    unbiased: u ~ U(0,1) stratified, then t = u^2 ~ Beta(1/2,1)  (equal-probability strata in t)
    capped:   u ~ U(0,1) stratified, t = u ~ U(0,1)
    (systematic sampling FROM THE PROPOSAL: stratify the uniform u, then map; stratifying t
    directly would sample the unbiased estimator from the wrong density -- mean 4/3.)
    """
    rng = random.Random(f"{seed}-tgrid-{ex_idx}")
    if estimator not in ("unbiased", "capped"):
        raise ValueError(f"unknown estimator: {estimator!r}")
    u = [(i + rng.random()) / samples for i in range(samples)]
    return sample_times(u, estimator)


def sample_weight(alpha_f, ap_f, oma_f, t, estimator, w_cap):
    """Per-sample multiplier applied to the masked-CE sum.

    estimator == "capped":   t ~ U(0,1), multiplier = min(w(t), w_cap)
                              -> biased LOW (model-dependent), NOT a bound (v2 numbers).
    estimator == "unbiased": t ~ Beta(1/2,1), multiplier = w(t) / q(t) = 2*sqrt(t)*w(t)
                              -> E[estimate] = NELBO (an estimate, not a certified bound).
    """
    if estimator == "capped":
        return weight(alpha_f, ap_f, oma_f, t, w_cap)
    if estimator == "unbiased":
        return 2.0 * math.sqrt(t) * weight(alpha_f, ap_f, oma_f, t, None)
    raise ValueError(f"unknown estimator: {estimator!r}")


def estimator_metadata(estimator):
    """What the output JSON says about itself."""
    unbiased = estimator == "unbiased"
    return {
        "estimator": estimator,
        "time_proposal": "uniform" if not unbiased else "beta(1/2,1), floored at 1e-12",
        "objective": "conditional MDLM NELBO (an upper bound on the NLL)",
        "estimator_unbiased_for_nelbo": unbiased,
        "estimate_is_a_certified_bound": False,
        "note": (
            "E[estimate] = NELBO. A finite-sample estimate can fall below the NLL "
            "(Monte-Carlo error; 'se' is the across-example standard error)."
            if unbiased else
            "v2 estimator: weight truncated at 1/t_min. Biased LOW (at most ~2.5% of the "
            "NELBO, model-dependent); NOT an upper bound; NOT schedule-invariant. "
            "Kept only to reproduce the v2 numbers."
        ),
    }


def nelbo_per_sample(ce, mbool, w_vec):
    """[S,K] CE at masked positions, [S,K] mask flags, [S] multipliers -> [S].

    Unmasked positions carry zero (their CE is irrelevant -- never masked).
    """
    return w_vec * ce.masked_fill(~mbool, 0.0).sum(dim=1)


def mask_prob(alpha_f, ap_f, oma_f, t):
    return oma_f(t)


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
    nelbo_per_sample_ = nelbo_per_sample(-true_logp, mbool.to(device), w_vec)
    return (float(nelbo_per_sample_.mean().item()), K, int(mbool.sum().item()))


# ----------------------------------------------------------------------- main
def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mdlm_lm_eval_model import MDLMEvalLM  # noqa: E402

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--t-min", type=float, default=0.05,
                    help="capped estimator only: weight cap = 1/t_min (v2 used 0.05)")
    ap.add_argument("--estimator", choices=["unbiased", "capped"], default="unbiased",
                    help="unbiased: importance-sampled, E[estimate] = NELBO (default). "
                         "capped: the v2 estimator -- reproduces the published numbers "
                         "but is biased LOW (model-dependent) and is NOT an upper bound")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["bf16", "float32"], default="bf16",
                    help="model dtype. bf16 = the v2 regime. WARNING: in bf16 this model's "
                         "BIDIRECTIONAL forward is numerically unstable (same input, token CE "
                         "differing by tens of percent across attention kernels and batch shapes); "
                         "float32 is kernel/batch-invariant and is the reference for new numbers.")
    ap.add_argument("--batch-schedule", action="store_true", help="also run quad schedule (invariance check)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    w_cap = 1.0 / args.t_min
    schedules = ["linear", "quad"] if args.batch_schedule else ["linear"]
    meta = estimator_metadata(args.estimator)
    is_ub = meta["estimator_unbiased_for_nelbo"]

    print(f"[elbo] loading checkpoint {args.checkpoint}", flush=True)
    model = MDLMEvalLM(
        checkpoint=args.checkpoint, device=args.device, batch_size=1,
        scoring="pl", attn_implementation="sdpa",
    )
    if args.dtype == "float32":
        model.model.to(torch.float32)
    print(f"[elbo] mask_token_id={model.mask_token_id} pad={model.pad_token_id} bidir={model.bidirectional} "
          f"dtype={next(model.model.parameters()).dtype}", flush=True)

    data = load_lambada(args.limit)
    print(f"[elbo] {len(data)} LAMBADA examples; samples={args.samples}; estimator={args.estimator}"
          + (f"; t_min={args.t_min} (w_cap={w_cap:.1f})" if args.estimator == "capped" else ""), flush=True)

    encoded = []
    for ctx, cont in data:
        whole = model.tok_encode(ctx + cont)
        n_ctx = len(model.tok_encode(ctx))
        if n_ctx > len(whole):
            n_ctx = len(whole)
        encoded.append((whole, n_ctx))

    # Per-example STRATIFIED time grids (never a grid shared across examples: its error
    # would be common to every example and invisible to the across-example SE).
    # Paired design: both schedules consume the SAME per-example draws; only u -> t differs.
    grids = [example_time_grid(args.seed, i, args.samples, args.estimator) for i in range(len(encoded))]

    results = {"checkpoint": args.checkpoint, "label": args.label, "samples": args.samples,
               "t_min": args.t_min, "w_cap": w_cap, "seed": args.seed, "n_examples": len(encoded),
               "dtype": args.dtype, "time_grid": "per-example, stratified (systematic jittered)",
               **meta,
               "schedules": {}}

    for sched in schedules:
        alpha_f, ap_f, oma_f = SCHEDULES[sched]
        t0 = time.time()
        tot_nelbo = 0.0
        tot_tokens = 0
        tot_masked = 0
        per_tok = []
        for ex_idx, (whole, n_ctx) in enumerate(encoded):
            samples = grids[ex_idx]
            mp_vec = torch.tensor([mask_prob(alpha_f, ap_f, oma_f, t) for t in samples])      # [S]
            w_vec = torch.tensor([sample_weight(alpha_f, ap_f, oma_f, t, args.estimator, w_cap) for t in samples])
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
        ppl_label = "PPL(NELBO estimate)" if is_ub else "PPL(capped; biased low; not a bound)"
        print(f"[{sched}] per-token NELBO = {mean_per_tok:.4f} (SE {se:.4f})  "
              f"bpc = {mean_per_tok/LN2:.4f}  {ppl_label} = {math.exp(min(mean_per_tok,20)):.3f}  "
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
