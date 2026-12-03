# Evaluation result records

Committed **verbatim** — these are the files the evaluation scripts wrote for the two
matched-ablation checkpoints (gated / uniform). They are records, not living documents;
nothing in them has been edited. Read them with the notes below.

| file | metric | produced by |
|---|---|---|
| `generative-eval.json` | C — generative gold-match on the 40-prompt set (the **v2 record**) | `scripts/score_generative.py` on generations made with `--max-new-tokens 8 --num-steps 16` (bf16; the command is now `scripts/run_generative_eval.sh`) |
| `generative-eval-bf16.json` + `generations-{gated,uniform}-bf16.json` | C — exact reproduction of the v2 record, with its inputs | `scripts/run_generative_eval.sh` (`DTYPE=bf16`) |
| `generative-eval-float32.json` + `generations-{gated,uniform}-float32.json` | C — the **precision reference**: gated 0.975, uniform 0.125 | `scripts/run_generative_eval.sh` (`DTYPE=float32`) |
| `generative-grid.json` | C — settings grid: score vs `--max-new-tokens` {3,4,8,16,64} × `--num-steps` {8,16,32} | `scripts/generative_grid.py` |
| `precision-probe/precision-probe.json` | the evidence for erratum 6: one fixed input under {bf16,fp32} × {sdpa,eager} × batch {1,3,8}, bidirectional and causal; 60-example fp32-vs-bf16 NELBO | `scripts/precision_probe.py` |
| `elbo-gated.json`, `elbo-uniform.json` | B — diffusion-native NELBO on LAMBADA | `scripts/mdlm_elbo_eval.py` |
| `ablation-eval-ar-gated.json`, `ablation-eval-ar-uniform.json` | D — ARC / HellaSwag / WinoGrande / MMLU / LAMBADA via lm-eval, **autoregressive scoring** (`"scoring": "ar"`) | `scripts/run_standard_eval.py` |
| `ablation-significance-ar.json` | D — paired two-sample z-scores | `scripts/compare_ablation_significance.py` |

## Read the NELBO files with this in mind

`elbo-gated.json` and `elbo-uniform.json` carry `"t_min": 0.05, "w_cap": 20.0` and no
`"estimator"` key: they were produced by the **weight-capped** estimator, which truncates
the NELBO weight at 20. For a single-token continuation (the typical LAMBADA case — mean
continuation length in these runs is 1.26 tokens) that estimator's expectation is
`0.975 × NLL`: it is biased **low** and is **not an upper bound** on the NLL. The v2.0.0
paper labels these numbers "upper bounds"; that label is an erratum (see the top-level
README).

Three properties the capped scores do **not** have:

- **Not a common factor across cells.** The bias is model-dependent (exactly 2.5% of the
  NELBO for one token; about (mean single-masked CE)/40 per token for longer
  continuations), so `capped_gated − capped_uniform` is not a fixed multiple of the NELBO
  gap. A small gap can in principle reverse under the cap.
- **Not schedule-invariant.** Under the cap the linear and quadratic schedules target
  different quantities (0.975 vs 0.952 of the CE for one token), so the invariance figure
  in `elbo-gated.json` compared two differently-biased scores.
- **Bounded.** The bias is at most ~2.5% of the NELBO per cell, so the published 0.61-nat
  gap exceeds the worst-case differential bias (≈ 0.18 nats): the ranking is robust, by a
  bound rather than by a common factor. The gap and its z-score will shift in a corrected
  evaluation.

`scripts/mdlm_elbo_eval.py` now defaults to an unbiased importance-sampled estimator and
records `estimator`, `estimator_unbiased_for_nelbo: true` and
`estimate_is_a_certified_bound: false` in its output — the *expectation* equals the NELBO
(which is an upper bound on the NLL); a finite-sample estimate of it can fall below the
NLL, with Monte-Carlo error reported as `se`. A re-evaluation with it will be added here
alongside these files when it completes; these files stay as the record of what the paper
reported.

## Precision: read every *bidirectional* bf16 number with this in mind

Found 2026-12-03 while validating the NELBO estimator against brute force; evidence in
`precision-probe/precision-probe.json` (`scripts/precision_probe.py`). In bf16, these
checkpoints' **bidirectional** forward is numerically unstable: for one fixed masked input
the token cross-entropy ranges over 4.33–6.90 (gated) and 1.78–10.04 (uniform) across
attention kernels (SDPA vs eager) and batch shapes (B = 1 vs 3 vs 8), while fp32 gives
6.306 and 13.94 for every configuration. The **causal** forward varies by at most ~4% in bf16.

- **Metric B** (`elbo-*.json`, bf16, bidirectional): affected. Per-example NELBO errors of
  −52%…+164% (gated) and −35%…+58% (uniform) mostly cancel in aggregate — over 60 LAMBADA
  examples fp32 shifts the capped NELBO by −5.2% (gated) and +0.8% (uniform), opposite
  directions — so the v2 absolute numbers are not the model's NELBO to within several
  percent, and no per-example v2 number can be trusted. The re-evaluation runs in fp32
  (`--dtype float32`) with the unbiased estimator.
- **Metric C** (generative, bf16, bidirectional sampling): the headline is robust — fp32 gives
  gated 0.975 / uniform 0.125 gold-match and 0.000 / 0.825 collapse, against 0.950 / 0.125 and
  0.025 / 0.825 in bf16 — although 3/40 (gated) and 2/40 (uniform) individual outputs differ.
- **Metric D** (`ablation-eval-ar-*.json`, causal AR scoring): stable; unaffected.

Both the sampler and the NELBO evaluator take `--dtype {bf16,float32}` (bf16 = the v2 regime).

## Paths

Any absolute path inside a record (for example a `checkpoint` field) is the path in the
originating lab's tree at the time of the run and is kept verbatim.
