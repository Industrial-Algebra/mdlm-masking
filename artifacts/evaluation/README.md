# Evaluation result records

Committed **verbatim** — these are the files the evaluation scripts wrote for the two
matched-ablation checkpoints (gated / uniform). They are records, not living documents;
nothing in them has been edited. Read them with the notes below.

| file | metric | produced by |
|---|---|---|
| `generative-eval.json` | C — generative gold-match on the 40-prompt set | `scripts/score_generative.py` |
| `elbo-gated.json`, `elbo-uniform.json` | B — diffusion-native NELBO on LAMBADA | `scripts/mdlm_elbo_eval.py` |
| `ablation-eval-ar-gated.json`, `ablation-eval-ar-uniform.json` | D — ARC / HellaSwag / WinoGrande / MMLU / LAMBADA via lm-eval | `scripts/run_standard_eval.py` |
| `ablation-significance-ar.json` | D — paired two-sample z-scores | `scripts/compare_ablation_significance.py` |

## Read the NELBO files with this in mind

`elbo-gated.json` and `elbo-uniform.json` carry `"t_min": 0.05, "w_cap": 20.0` and no
`"estimator"` key: they were produced by the **weight-capped** estimator, which truncates
the NELBO weight at 20. For a single-token continuation (the typical LAMBADA case — mean
continuation length in these runs is 1.26 tokens) that estimator's expectation is
`0.975 × NLL`: it is biased **low** by about 2.5% and is **not an upper bound** on the NLL.
The v2.0.0 paper labels these numbers "upper bounds"; that label is an erratum (see the
top-level README).

What is unaffected: the gated–uniform **comparison** (the same factor applies to both
cells; `z ≈ 10`). What is affected: the absolute values (3.30 / 3.91 nats/token) and any
"bound" statement about them.

`scripts/mdlm_elbo_eval.py` now defaults to an unbiased importance-sampled estimator
and records `"estimator"` and `"upper_bound_on_nll"` in its output. A re-evaluation with
it will be added here alongside these files when run; these files stay as the record of
what the paper reported.

## Paths

Any absolute path inside a record (for example a `checkpoint` field) is the path in the
originating lab's tree at the time of the run and is kept verbatim.
