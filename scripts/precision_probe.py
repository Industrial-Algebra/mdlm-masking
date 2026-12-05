#!/usr/bin/env python3
"""Precision probe: is the forward pass of the ablation checkpoints invariant to dtype,
attention kernel and batch shape? Writes reports/precision-probe/precision-probe.json.

Two parts, both on the real checkpoints:

  kernel_batch : ONE fixed input (first LAMBADA example, first continuation token masked)
                 is scored under {bf16, fp32} x {sdpa, eager} x batch rows {1, 3, 8}, for the
                 bidirectional forward (the one metric B / the PL evaluation uses) and the causal
                 forward (the generative sampler's, metric C; also metric D's AR scoring). If the
                 forward were invariant every number in a row would be equal. fp32 is; bf16 is not,
                 for the bidirectional forward.
  corpus_60    : the v2 configuration (capped estimator, S=100, seed 1337, SHARED grid as in
                 v2 so the grid error cancels in the ratio) on the first 60 LAMBADA examples,
                 bf16 vs fp32, paired per example.

Usage: python scripts/precision_probe.py [--examples 60] [--output reports/precision-probe/precision-probe.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from mdlm_lm_eval_model import MDLMEvalLM  # noqa: E402

_spec = importlib.util.spec_from_file_location("mdlm_elbo_eval", os.path.join(ROOT, "scripts", "mdlm_elbo_eval.py"))
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)

CELLS = ("gated", "uniform")
CKPT = {c: f"artifacts/generated/ablation-{c}-bidir-1.5b/checkpoint" for c in CELLS}
DTYPES = {"bf16": torch.bfloat16, "float32": torch.float32}
ATTNS = ("sdpa", "eager")
BATCH = (1, 3, 8)


def fixed_input(model):
    ctx, cont = m.load_lambada(None)[0]
    whole = model.tok_encode(ctx + cont)
    n_ctx = len(model.tok_encode(ctx))
    ids = torch.tensor(whole, dtype=torch.long)
    masked = ids.clone()
    masked[n_ctx] = model.mask_token_id  # first continuation token masked
    return ids, masked, n_ctx


def token_ce(model, ids, masked, pos, B, bidirectional):
    """Cross-entropy of the true token at `pos`.

    bidirectional: the logits AT pos attend to the whole sequence (mask included) and
    predict the masked token. causal: the production AR shift -- the logits at pos-1 predict
    the token at pos from the prefix; the mask at pos is invisible to them.
    """
    model.bidirectional = bidirectional
    inp = masked.unsqueeze(0).repeat(B, 1).to(model.model.device)
    attn2d = torch.ones_like(inp)
    with torch.no_grad():
        logits = model._forward(inp, attn2d)  # [B, T, V]
    lp = pos if bidirectional else pos - 1
    target = ids[pos].to(logits.device).expand(B)
    per_row = F.cross_entropy(logits[:, lp].float(), target, reduction="none")
    return per_row.cpu().tolist()


def corpus(model, enc, grid):
    model.bidirectional = True  # token_ce() flips this; metric B is the bidirectional forward
    ts, mp, wv = grid
    tot = tok = 0.0
    per_ex = []
    for i, (w, nc) in enumerate(enc):
        res = m.elbo_for_example(model, w, nc, mp, wv, 1337, i)  # (NELBO, K, n_masked, ...SD fields)
        nb, K = res[0], res[1]
        tot += nb
        tok += K
        per_ex.append(nb / K)
    return tot / tok, per_ex


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", type=int, default=60)
    ap.add_argument("--output", default=os.path.join(ROOT, "reports", "precision-probe", "precision-probe.json"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    out = {"generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "checkpoints": CKPT, "kernel_batch": {}, "corpus": {}}
    data = m.load_lambada(None)[: a.examples]
    # v2's SHARED capped grid (seed 1337): identical for every example and every dtype, so
    # the dtype effect is a clean paired comparison.
    rng = random.Random("1337-tgrid")
    ts = [rng.random() for _ in range(100)]
    grid = (torch.tensor(ts),
            torch.tensor([m.mask_prob(*m.SCHEDULES["linear"], t) for t in ts]),
            torch.tensor([m.sample_weight(*m.SCHEDULES["linear"], t, "capped", 20.0) for t in ts]))

    for cell in CELLS:
        out["kernel_batch"][cell] = {}
        out["corpus"][cell] = {}
        for attn in ATTNS:
            model = MDLMEvalLM(checkpoint=CKPT[cell], device=a.device, batch_size=1, scoring="pl",
                               attn_implementation=attn)
            ids, masked, pos = fixed_input(model)
            enc = []
            for ctx, cont in data:
                w = model.tok_encode(ctx + cont)
                enc.append((w, min(len(model.tok_encode(ctx)), len(w))))
            for dname, dtype in DTYPES.items():
                model.model.to(dtype)
                row = out["kernel_batch"][cell].setdefault(dname, {})
                row[attn] = {f"B{B}": {"bidirectional": token_ce(model, ids, masked, pos, B, True),
                                       "causal": token_ce(model, ids, masked, pos, B, False)}
                             for B in BATCH}
                print(f"[{cell}/{dname}/{attn}] " + "  ".join(
                    f"B{B}: bidir {row[attn][f'B{B}']['bidirectional'][0]:.4f} causal {row[attn][f'B{B}']['causal'][0]:.4f}"
                    for B in BATCH), flush=True)
                if attn == "sdpa":
                    nelbo, per_ex = corpus(model, enc, grid)
                    out["corpus"][cell][dname] = {"per_token_nelbo_capped": nelbo, "n_examples": len(enc)}
                    print(f"[{cell}/{dname}] corpus per-token NELBO (capped, {len(enc)} ex) = {nelbo:.4f}", flush=True)
                    out["corpus"][cell][dname]["_per_example"] = per_ex
            del model
            torch.cuda.empty_cache()
        c = out["corpus"][cell]
        b, f = c["bf16"].pop("_per_example"), c["float32"].pop("_per_example")
        rel = sorted(fi / bi - 1 for bi, fi in zip(b, f) if bi > 0)
        c["float32_vs_bf16"] = {
            "corpus_relative_change": c["float32"]["per_token_nelbo_capped"] / c["bf16"]["per_token_nelbo_capped"] - 1,
            "per_example_relative_change_p10": rel[len(rel) // 10],
            "per_example_relative_change_median": rel[len(rel) // 2],
            "per_example_relative_change_p90": rel[9 * len(rel) // 10]}
        print(f"[{cell}] fp32 vs bf16: corpus {100*c['float32_vs_bf16']['corpus_relative_change']:+.2f}%  "
              f"per-example p10 {100*rel[len(rel)//10]:+.0f}%  median {100*rel[len(rel)//2]:+.0f}%  "
              f"p90 {100*rel[9*len(rel)//10]:+.0f}%", flush=True)

    # invariance summary: spread of the CE across (kernel, batch) for the fixed input
    for cell in CELLS:
        for dname in DTYPES:
            vals = [v[f"B{B}"]["bidirectional"][0] for v in out["kernel_batch"][cell][dname].values() for B in BATCH]
            cvals = [v[f"B{B}"]["causal"][0] for v in out["kernel_batch"][cell][dname].values() for B in BATCH]
            out["kernel_batch"][cell][dname]["_spread_bidirectional"] = max(vals) - min(vals)
            out["kernel_batch"][cell][dname]["_spread_causal"] = max(cvals) - min(cvals)
    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    with open(a.output, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
