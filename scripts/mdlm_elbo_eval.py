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
  w(t) at 1/t_min. Its bias is LOW and MODEL-DEPENDENT, and it depends on the
  schedule and on the mask-pattern profile: for a single-token continuation
  2.500% of the NELBO under the linear schedule and 4.836% under the quadratic; for
  a two-token continuation 4.92% on single-mask patterns but 0.083% on the
  fully-masked pattern (linear). On sparsely-masked patterns the loss grows with
  the continuation length (single-mask: 4.9% at K=2, 7.3% at K=3, 21.6% at K=10);
  the aggregate depends on how the CE is spread over co-masking patterns. It is
  NOT an upper bound (the v2 paper's 'upper bound' label is an erratum), NOT a
  common factor across models or schedules, and NOT schedule-invariant. No
  unconditional bound on the differential bias exists, so a comparison of capped
  scores does not certify a ranking; the unbiased re-evaluation (in progress) is
  what will. Kept ONLY to replay the v2 experiment -- and a replay of the v2
  REALIZATION additionally needs --time-grid shared-v2 --dtype bf16 (v2 drew one
  shared grid and ran in bf16; see --time-grid and --dtype).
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
    # replay the v2 EXPERIMENT (its estimator, its shared time grid, its dtype):
    #   add --estimator capped --t-min 0.05 --samples 100 --time-grid shared-v2 --dtype bf16
    # (whether the committed v2 numbers are reproduced to the digit also depends on bf16
    #  kernel behaviour on your hardware: the bidirectional forward is not kernel-invariant)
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


def time_grids(mode, seed, n_examples, samples, estimator):
    """All per-example time grids under a named time-grid DESIGN.

    per-example : example_time_grid() for each example (the default; the across-example SE
                  draws a stratified grid per example (default): each example owns its grid, so the
                  grid's error averages across examples; the within-example MC error is reported
                  separately as se_monte_carlo, and `se` is the example-cluster SE).
    shared-v2   : the ONE unstratified grid v2 drew with random.Random(f"{seed}-tgrid")
                  for every example -- replays v2's experiment, common grid error included.
    """
    if mode == "per-example":
        return [example_time_grid(seed, i, samples, estimator) for i in range(n_examples)]
    if mode == "shared-v2":
        rng = random.Random(f"{seed}-tgrid")
        shared = sample_times([rng.random() for _ in range(samples)], estimator)
        return [list(shared) for _ in range(n_examples)]
    raise ValueError(f"unknown time-grid design: {mode!r}")


def ratio_estimate_and_se(pairs):
    """Token-weighted NELBO R = Σ NELBO_i / Σ K_i and its example-cluster SE.

    R is a ratio estimator, so its SE is the delta-method / cluster SE of the ratio,
        SE = sqrt(Σ (NELBO_i − R K_i)² / (n−1)) / (K̄ sqrt(n)),
    NOT the SE of the unweighted mean of per-token values (a different estimand as soon as
    the continuation lengths K_i differ; v2 reported that one against this estimate).
    """
    n = len(pairs)
    pairs = [tuple(x[:2]) for x in pairs]  # accept (NELBO, K) or (NELBO, K, n_masked)
    tot = sum(nb for nb, _ in pairs)
    tok = sum(k for _, k in pairs)
    r = tot / tok if tok else float("nan")
    if n < 2 or tok == 0:
        return r, float("nan")
    kbar = tok / n
    s2 = sum((nb - r * k) ** 2 for nb, k in pairs) / (n - 1)
    return r, math.sqrt(s2) / (kbar * math.sqrt(n))


def partial_path(output, sched):
    return f"{output}.partial.{sched}.json"


def write_partial(path, done, per_ex, cfg):
    """Checkpoint: everything needed to resume this schedule without redoing an example."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"done": done, "per_example": per_ex, "config": cfg}, f)
    os.replace(tmp, path)


def load_partial(path, cfg):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        st = json.load(f)
    if st.get("config") != cfg:
        raise ValueError(f"{path} was written for a different experiment: {st.get('config')} != {cfg}")
    return st


def resume_plan(n_examples, state):
    """(start index, per-example records already done) for a resumed schedule.

    Validates the checkpoint's structure: 0 <= done <= n_examples, no more records than
    examples done (K=0 examples are legitimately omitted), every record a numeric triple
    (NELBO, K, n_masked) with K >= 1 and n_masked >= 0.
    """
    if not state:
        return 0, []
    done = state.get("done")
    if not isinstance(done, int) or isinstance(done, bool) or done < 0:
        raise ValueError(f"checkpoint has invalid done={done!r}")
    if done > n_examples:
        raise ValueError(f"checkpoint has {done} examples but the dataset has {n_examples}")
    recs = state.get("per_example")
    if not isinstance(recs, list) or len(recs) > done:
        raise ValueError(f"checkpoint has {len(recs) if isinstance(recs, list) else type(recs).__name__} records for {done} examples done")
    for r in recs:
        if not (isinstance(r, (list, tuple)) and len(r) in (3, 4, 5)
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in r)):
            raise ValueError(f"malformed per-example record {r!r}")
        if not (r[0] >= 0 and isinstance(r[1], int) and r[1] >= 1 and isinstance(r[2], int) and r[2] >= 0):
            raise ValueError(f"per-example record out of range {r!r}")
        if len(r) >= 4 and r[3] < 0:
            raise ValueError(f"per-example record out of range {r!r}")
        if len(r) == 5 and r[4] < 0:
            raise ValueError(f"per-example record out of range {r!r}")
    return done, [list(x) for x in recs]


def mc_variance_estimators(values):
    """Two estimates of Var(mean) of one example's S per-sample values.

    var_sd2_over_s:              sd^2 / S. Unbiased for iid draws; under the STRATIFIED grid it is
                                 biased UP by the between-stratum mean differences,
                                 E = Var + sum_s (mu_s - mu)^2 / (S (S-1)), so it is conservative
                                 in expectation, not an equality.
    var_successive_differences:  sum_s (X_{s+1} - X_s)^2 / (2 S (S-1)), the design-based
                                 estimator for a systematic (stratified, one draw per stratum)
                                 sample; approximately unbiased when adjacent strata have similar
                                 means, as they do for the smooth t-dependence here.
    """
    S = len(values)
    if S < 2:
        return {"var_sd2_over_s": float("nan"), "var_successive_differences": float("nan")}
    mu = sum(values) / S
    var_sd2 = sum((x - mu) ** 2 for x in values) / (S - 1) / S
    var_sys = sum((b - a) ** 2 for a, b in zip(values, values[1:])) / (2.0 * S * (S - 1))
    return {"var_sd2_over_s": var_sd2, "var_successive_differences": var_sys}


def ratio_mc_se(pairs, samples, time_grid="per-example"):
    """Monte-Carlo SE of the token-weighted ratio on THIS benchmark: the part of the
    estimate's randomness that comes from the mask/time draws, with the examples fixed.

    Records carry two SD-equivalents (4th: sample SD; 5th: successive-differences SD, i.e.
    sqrt(S * var_successive_differences)), so that Var(mean_i) = sd_i^2 / samples under either
    estimator; the draws are independent across examples, so SE = sqrt(sum_i sd_i^2 / samples) /
    sum_i K_i. Returns (se_successive_differences, se_sd2_conservative).

    NOT available under a SHARED grid (time_grid == 'shared-v2'): every example then sees the
    same grid, its error is common to all of them and cannot be estimated from within-example
    spread -> (nan, nan). This is also NOT the example-cluster SE: with deterministic per-example
    estimates it is 0 while the cluster SE (across-example dispersion) is not.
    """
    tot_k = sum(r[1] for r in pairs)
    if time_grid == "shared-v2" or not tot_k or not samples:
        return float("nan"), float("nan")
    if any(len(r) < 4 for r in pairs):   # legacy records carry no spread at all: unavailable, not zero
        return float("nan"), float("nan")
    sd_sd2 = sum(r[3] ** 2 for r in pairs)
    if any(len(r) < 5 for r in pairs):  # round-6 checkpoints carry no successive-differences SD
        return float("nan"), math.sqrt(sd_sd2 / samples) / tot_k
    sd_sys = sum(r[4] ** 2 for r in pairs)
    return math.sqrt(sd_sys / samples) / tot_k, math.sqrt(sd_sd2 / samples) / tot_k


def cap_loss_table(w_cap, n=200000):
    """Capped-estimator loss (percent of the uncapped expectation) for THE GIVEN cap, by
    quadrature on the actual weight functions: single-token continuations under the linear and
    quadratic schedules, and the single-mask / fully-masked components of a two-token
    continuation (linear). For the v2 cap (w_cap = 20): 2.500 / 4.836 / 4.917 / 0.083."""
    out = {}
    for sched in ("linear", "quad"):
        a, ap, oma = SCHEDULES[sched]
        for name, k, K in (("single_token", 1, 1), ("two_token_single_mask", 1, 2), ("two_token_fully_masked", 2, 2)):
            if sched == "quad" and name != "single_token":
                continue
            unc = capp = 0.0
            for i in range(n):
                t = (i + 0.5) / n
                pat = oma(t) ** k * (1 - oma(t)) ** (K - k)
                unc += weight(a, ap, oma, t, None) * pat
                capp += weight(a, ap, oma, t, w_cap) * pat
            out[f"{name}_{'quadratic' if sched == 'quad' else 'linear'}"] = 100.0 * (1.0 - capp / unc)
    return out


def checkpoint_fingerprint(checkpoint):
    """sha256 over the checkpoint's files BY CONTENT, excluding training-only state
    (optimizer.pt, scheduler.pt): config, every weight shard, tokenizer (the mask token id
    lives there), chat template, added tokens -- so that replacing the weights or the
    tokenizer at the same path changes the identity. A 3 GB shard takes a few seconds."""
    h = hashlib.sha256()
    # everything except training-only state (optimizer.pt, scheduler.pt): config, weights,
    # tokenizer (the mask token id lives there), chat template, added tokens
    files = sorted(f for f in os.listdir(checkpoint)
                   if f not in ("optimizer.pt", "scheduler.pt") and os.path.isfile(os.path.join(checkpoint, f)))
    if not any(f.endswith(".safetensors") for f in files):
        raise FileNotFoundError(f"no model weight shards in {checkpoint}")
    for f in files:
        h.update(f.encode())
        with open(os.path.join(checkpoint, f), "rb") as fh:
            for b in iter(lambda: fh.read(16 * 1024 * 1024), b""):
                h.update(b)
    return h.hexdigest()


def experiment_identity(checkpoint, t_min, w_cap, encoded, samples, estimator, dtype, time_grid, seed, schedule):
    """Everything a resumable checkpoint must agree on. The dataset is fingerprinted by the
    sha256 of the encoded (token ids, context length) pairs -- not by path or example count:
    a same-length dataset with different content, or the same ids with a different
    context/continuation boundary, must not be resumed."""
    h = hashlib.sha256(json.dumps([[list(map(int, w)), int(n)] for w, n in encoded]).encode()).hexdigest()
    return {"checkpoint": checkpoint, "checkpoint_sha256": checkpoint_fingerprint(checkpoint),
            "t_min": t_min, "w_cap": w_cap, "dataset_sha256": h,
            "n_examples": len(encoded), "samples": samples, "estimator": estimator, "dtype": dtype,
            "time_grid": time_grid, "seed": seed, "schedule": schedule}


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


def estimator_metadata(estimator, w_cap=None):
    """What the output JSON says about itself. The capped branch's loss figures are computed
    for the CONFIGURED cap (they are not 2.5% in general: at w_cap = 2 the single-token linear
    loss is 25%)."""
    unbiased = estimator == "unbiased"
    meta = {
        "estimator": estimator,
        "time_proposal": "uniform" if not unbiased else "beta(1/2,1), floored at 1e-12",
        "objective": "conditional MDLM NELBO (an upper bound on the NLL)",
        "estimator_unbiased_for_nelbo": unbiased,
        "estimate_is_a_certified_bound": False,
    }
    if unbiased:
        meta["note"] = (
            "E[estimate] = NELBO. A finite-sample estimate can fall below the NLL (Monte-Carlo "
            "error). 'se' is the example-cluster SE (across-example dispersion of the token-weighted "
            "ratio); 'se_monte_carlo' is the within-example MC error of the ratio on this benchmark "
            "(successive-differences estimator; 'se_monte_carlo_conservative' uses sd^2/samples)."
        )
        return meta
    if w_cap is None:
        raise ValueError("estimator_metadata('capped') needs w_cap")
    losses = cap_loss_table(w_cap)
    meta.update({
        "w_cap": w_cap,
        "loss_percent_by_quadrature": losses,
        "note": (
            "v2 estimator: weight truncated at w_cap. Biased LOW by a model-, schedule- and "
            "mask-pattern-dependent amount -- for THIS cap (see loss_percent_by_quadrature): "
            f"single token {losses['single_token_linear']:.3f}% (linear) / {losses['single_token_quadratic']:.3f}% "
            f"(quadratic); two-token single-mask component {losses['two_token_single_mask_linear']:.3f}%, "
            f"fully-masked component {losses['two_token_fully_masked_linear']:.3f}% (linear). "
            "NOT an upper bound; NOT schedule-invariant; not a common factor across models. "
            "Kept only to replay the v2 experiment (with --time-grid shared-v2 --dtype bf16; v2 used w_cap=20)."
        ),
    })
    return meta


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
    Returns (nelbo_cont, n_cont_tokens, n_masked_total, sample_sd, sd_systematic) -- the last two
    are SD-equivalents for the within-example Monte-Carlo error (see mc_variance_estimators).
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
        return (0.0, 0, 0, 0.0, 0.0)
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
    vals = nelbo_per_sample_.tolist()
    v = mc_variance_estimators(vals)
    sd = float(nelbo_per_sample_.std(unbiased=True).item()) if S > 1 else float("nan")
    sd_sys = math.sqrt(S * v["var_successive_differences"]) if S > 1 else float("nan")
    return (float(nelbo_per_sample_.mean().item()), K, int(mbool.sum().item()), sd, sd_sys)


# ----------------------------------------------------------------------- main
def ppl_of(nelbo_per_token):
    """exp of the reported NELBO -- never silently capped (a cap at exp(20) used to hide
    large values). Beyond exp(709) the float range ends: the result is inf, and the run must
    still write its JSON (an OverflowError here once aborted a run before the output)."""
    try:
        return math.exp(nelbo_per_token)
    except OverflowError:
        return float("inf")


def bits_per(encoded, conts, nelbo_total):
    """(bits per scored token, bits per scored character) for a schedule.

    R10-F1: the v2 paper (and the v2 JSON field 'bpc') reported bits per TOKEN as 'bpc'.
    Bits per character -- what 'bpc' normally means on LAMBADA -- divides by the scored
    continuations' characters (the continuation includes its leading space). Examples with
    no continuation token are unscored and contribute to neither denominator."""
    ln2 = math.log(2)
    toks = sum(max(0, len(w) - min(nc, len(w))) for w, nc in encoded)
    chars = sum(len(c) for (w, nc), c in zip(encoded, conts) if len(w) - min(nc, len(w)) > 0)
    if toks == 0 or chars == 0:
        return float("nan"), float("nan")
    return nelbo_total / ln2 / toks, nelbo_total / ln2 / chars


def schedule_invariance(lin, quad):
    """Relative disagreement between the linear and quadratic schedule estimates. With both
    estimates zero (an all-unmasked realization) the ratio is undefined -> unavailable."""
    if max(lin, quad) <= 0:
        return {"linear": lin, "quad": quad, "rel_disagreement": float("nan"), "ok": None,
                "note": "unavailable: both schedule estimates are zero (no token was ever masked)"}
    rel = abs(lin - quad) / max(lin, quad)
    return {"linear": lin, "quad": quad, "rel_disagreement": rel, "ok": rel < 0.10}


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
                         "capped: the v2 estimator -- replays the v2 EXPERIMENT (with --time-grid "
                         "shared-v2 --dtype bf16 --t-min 0.05) but is biased LOW by a model-, schedule- and "
                         "pattern-dependent amount that depends on the cap (for the v2 cap 20: 2.5% linear / "
                         "4.8% quadratic for a single token; the exact figures for the configured cap are "
                         "written to the output metadata) and is NOT an upper bound")
    ap.add_argument("--time-grid", choices=["per-example", "shared-v2"], default="per-example",
                    help="per-example: stratified grid per example (default: each example owns its grid, "
                         "so the grid's integration error averages across examples instead of being a "
                         "common factor). shared-v2: the ONE shared grid v2 "
                         "drew with random.Random(f'{seed}-tgrid') -- replays v2's experiment, "
                         "including its common grid error.")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["bf16", "float32"], default="bf16",
                    help="model dtype. bf16 = the v2 regime. WARNING: in bf16 this model's "
                         "BIDIRECTIONAL forward is numerically unstable (same input, token CE "
                         "differing by tens of percent across attention kernels and batch shapes); "
                         "float32 is kernel/batch-invariant to within 0.02% (precision_probe.py) and is the reference for new numbers.")
    ap.add_argument("--batch-schedule", action="store_true", help="also run quad schedule (invariance check)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--save-every", type=int, default=500,
                    help="checkpoint per-example results every N examples to <output>.partial.<schedule>.json")
    ap.add_argument("--resume", action="store_true",
                    help="skip the examples already in a matching checkpoint (full experiment identity: "
                         "checkpoint, cap, dataset fingerprint, seed/samples/estimator/dtype/grid/schedule)")
    args = ap.parse_args()
    if args.samples < 2:
        ap.error("--samples must be >= 2: the within-example Monte-Carlo error needs a per-sample spread")

    w_cap = 1.0 / args.t_min
    schedules = ["linear", "quad"] if args.batch_schedule else ["linear"]
    meta = estimator_metadata(args.estimator, w_cap)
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
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)  # checkpoints live beside the output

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
    grids = time_grids(args.time_grid, args.seed, len(encoded), args.samples, args.estimator)

    results = {"checkpoint": args.checkpoint, "label": args.label, "samples": args.samples,
               "t_min": args.t_min, "w_cap": w_cap, "seed": args.seed, "n_examples": len(encoded),
               "dtype": args.dtype, "time_grid": {"per-example": "per-example, stratified (systematic jittered)",
                                                       "shared-v2": "shared across examples, v2 replay (unstratified)"}[args.time_grid],
               **meta,
               "schedules": {}}

    for sched in schedules:
        alpha_f, ap_f, oma_f = SCHEDULES[sched]
        t0 = time.time()
        tot_nelbo = 0.0
        tot_tokens = 0
        tot_masked = 0
        per_tok = []
        per_ex = []  # (NELBO_i, K_i): the reported estimate is the token-weighted ratio
        cfg = experiment_identity(args.checkpoint, args.t_min, w_cap, encoded, args.samples, args.estimator,
                                  args.dtype, args.time_grid, args.seed, sched)
        ppath = partial_path(args.output, sched)
        if args.resume and os.path.exists(ppath):
            start, per_ex = resume_plan(len(encoded), load_partial(ppath, cfg))
            print(f"  [{sched}] resuming after {start} examples from {ppath}", flush=True)
        else:
            start = 0
        todo = list(enumerate(encoded))[start:]
        for ex_idx, (whole, n_ctx) in todo:
            samples = grids[ex_idx]
            mp_vec = torch.tensor([mask_prob(alpha_f, ap_f, oma_f, t) for t in samples])      # [S]
            w_vec = torch.tensor([sample_weight(alpha_f, ap_f, oma_f, t, args.estimator, w_cap) for t in samples])
            nelbo_cont, K, n_masked, sd_i, sd_sys_i = elbo_for_example(model, whole, n_ctx, mp_vec, w_vec, args.seed, ex_idx)
            tot_nelbo += nelbo_cont
            tot_tokens += K
            tot_masked += n_masked
            if K > 0:
                per_tok.append(nelbo_cont / K)
                per_ex.append((nelbo_cont, K, n_masked, sd_i, sd_sys_i))
            if args.device.startswith("cuda") and (ex_idx + 1) % 100 == 0:
                torch.cuda.empty_cache()  # variable-length fp32 batches fragment the caching allocator
            if (ex_idx + 1) % 500 == 0:
                print(f"  [{sched}] {ex_idx+1}/{len(encoded)} ({time.time()-t0:.0f}s)", flush=True)
            if args.save_every > 0 and (ex_idx + 1) % args.save_every == 0:
                write_partial(ppath, ex_idx + 1, [list(x) for x in per_ex], cfg)
        if start > 0:
            # per-example records are (NELBO, K, n_masked) in dataset order; recompute the sums
            per_ex = [tuple(x) for x in per_ex]
            per_tok = [nb / k for nb, k, *_ in per_ex]
            tot_nelbo = sum(nb for nb, *_ in per_ex)
            tot_tokens = sum(r[1] for r in per_ex)
            tot_masked = sum(r[2] for r in per_ex)
        n = max(1, len(per_ex))
        mean_per_tok, se = ratio_estimate_and_se(per_ex)
        se_mc, se_mc_cons = ratio_mc_se(per_ex, args.samples, args.time_grid)
        if n > 1:
            m = sum(per_tok) / n
            se_unweighted = math.sqrt(sum((x - m) ** 2 for x in per_tok) / (n - 1) / n)
        else:
            m, se_unweighted = mean_per_tok, float("nan")
        _, bpc_char = bits_per(encoded, [c for _, c in data], tot_nelbo)
        sched_res = {
            "mean_nelbo_per_token": mean_per_tok, "se": se,
            "se_method": "example-cluster delta-method SE of the token-weighted ratio sum(NELBO_i)/sum(K_i) "
                         "(across-example dispersion; not the Monte-Carlo error)",
            "se_monte_carlo": se_mc,
            "se_monte_carlo_method": "within-example mask/time MC error of the ratio on this benchmark, "
                                     "sqrt(sum_i var_i) / sum_i K_i with var_i from the successive-differences "
                                     "(design-based, systematic-sample) variance estimator; NaN under a shared grid",
            "se_monte_carlo_conservative": se_mc_cons,
            "se_monte_carlo_conservative_method": "same with var_i = sd_i^2 / samples: unbiased for iid draws, "
                                                  "biased UP under the stratified grid (between-stratum mean differences)",
            "se_monte_carlo_note": ("every example sees the same grid under --time-grid shared-v2: its error is "
                                   "common to all examples and not estimable from within-example spread"
                                   if args.time_grid == "shared-v2" else ""),
            "unweighted_mean_nelbo_per_token": m, "se_unweighted_mean": se_unweighted,
            "per_example": [list(x) for x in per_ex],
            "bits_per_token": mean_per_tok / LN2, "bits_per_character": bpc_char,
            "bits_per_character_note": "scored continuations' characters incl. leading space; the v2 paper's 'bpc' was bits per TOKEN",
            "ppl": ppl_of(mean_per_tok), "ppl_note": "exp of the reported NELBO; inf if beyond float range",
            "mean_nelbo_per_example": tot_nelbo / n,
            "total_tokens": tot_tokens, "total_masked": tot_masked,
            "mean_continuation_tokens": tot_tokens / n, "elapsed_sec": time.time() - t0,
        }
        results["schedules"][sched] = sched_res
        ppl_label = "PPL(NELBO estimate)" if is_ub else "PPL(capped; biased low; not a bound)"
        print(f"[{sched}] per-token NELBO = {mean_per_tok:.4f} (cluster SE {se:.4f}, MC SE {se_mc:.4f}, "
              f"MC SE conservative {se_mc_cons:.4f})  "
              f"bits/token = {mean_per_tok/LN2:.4f}  bits/char = {bpc_char:.4f}  {ppl_label} = {ppl_of(mean_per_tok):.3f}  "
              f"[{time.time()-t0:.0f}s]", flush=True)

    if args.batch_schedule:
        lin = results["schedules"]["linear"]["mean_nelbo_per_token"]
        quad = results["schedules"]["quad"]["mean_nelbo_per_token"]
        inv = schedule_invariance(lin, quad)
        results["schedule_invariance"] = inv
        verdict = "unavailable" if inv["ok"] is None else ("OK" if inv["ok"] else "CHECK (bug?)")
        print(f"[invariance] linear={lin:.4f} quad={quad:.4f} rel={inv['rel_disagreement']:.3%} -> {verdict}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[elbo] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
