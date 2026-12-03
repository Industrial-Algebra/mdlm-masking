# Evaluation result records

Committed **verbatim** — these are the files the evaluation scripts wrote for the two
matched-ablation checkpoints (gated / uniform). They are records, not living documents;
nothing in them has been edited. Read them with the notes below.

| file | metric | produced by |
|---|---|---|
| `generative-eval.json` | C — generative gold-match on the 40-prompt set | `scripts/score_generative.py` |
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

## Paths

Any absolute path inside a record (for example a `checkpoint` field) is the path in the
originating lab's tree at the time of the run and is kept verbatim.
