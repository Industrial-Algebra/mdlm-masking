# Don't Mask That Period: Structural-Frequency Masking for Causal Masked Diffusion Language Models

Reproduction code for the paper: **"Don't Mask That Period: Structural-Frequency
Masking for Causal Masked Diffusion Language Models"** (Justin Elliott Cobb,
Industrial Algebra, 2026).

> **Paper (deposit of record):** [10.5281/zenodo.24508859](https://doi.org/10.5281/zenodo.24508859)
> (concept DOI — resolves to the latest version). The version described here is
> **v2.0.0**, deposited 2026-11-25: [10.5281/zenodo.24518382](https://doi.org/10.5281/zenodo.24518382),
> CC-BY-4.0.

This repository contains the code, the evaluation sets, and the evaluation result
records behind the paper: fine-tuning a pretrained autoregressive language model as
a masked diffusion language model (MDLM) with a **structural-frequency mask gate**
(never mask punctuation; mask rare tokens more), and the evaluation protocol that
shows the gate is a generative-quality lever while leaving standard benchmarks
statistically unchanged.

**Naming note:** the trainer's gate flag and a few internal comments predate the v2
revision, which renamed the method (the gate is a binary structural-frequency
product, not a Bayesian mechanism). The flag kept its old name for command
compatibility with the published runs, but its *sense* changed with the rename:
the gate is **on by default**; pass `--no-bayesian-mask` to turn it **off**.
(`--bayesian-mask` does not exist.)

**See [Known errata in the v2.0.0 paper text](#known-errata-in-the-v200-paper-text)
before quoting numbers from the paper.**

## Repository Layout

| Path | Purpose |
|------|---------|
| `scripts/mdlm_trainer.py` | Fine-tune an AR model as an MDLM (structural-frequency gate on by default) |
| `scripts/mdlm_sampler.py` | Sample from an MDLM (token / block / critic modes) |
| `scripts/make_c4_subset.py` | Deterministic generator of the paper's C4 training subset |
| `scripts/mdlm_eval_backend.py` | lm-eval backend for AR-style benchmark scoring |
| `scripts/mdlm_lm_eval_model.py` | lm-eval model wrapper (masked-span pseudo-likelihood by default; `--scoring ar` for causal autoregressive likelihood) used by the eval entrypoints |
| `scripts/score_generative.py` | **Scorer for the paper's primary evidence** (metric C) |
| `scripts/mdlm_elbo_eval.py` | Diffusion-native NELBO evaluation (metric B) — unbiased estimator by default |
| `scripts/compare_ablation_significance.py` | Paired two-sample significance (metric D) |
| `scripts/run_ablation_cell.sh` | One matched ablation cell (the released protocol) |
| `scripts/run_ablation_elbo.sh`, `scripts/run_ablation_eval_ar.sh` | Metric B / D evaluation drivers |
| `scripts/run_ablation_eval.sh`, `scripts/run_standard_eval.py` | Lab automation record (dual-node; provenance, not portable) and its eval entrypoint |
| `scripts/test_*.py` | Unit tests for the trainer, sampler, eval backend, and NELBO estimator |
| `examples/datasets/eval/factual-gold.jsonl` | **The 40-prompt gold-answered set** (primary evidence) |
| `examples/datasets/prompts-expanded.jsonl` | The v1 50-prompt set (secondary, superseded) |
| `artifacts/ablation-gated-bidir-1.5b/` | Gated-cell run record: trainer config, summary, metrics, retrospective provenance |
| `artifacts/ablation-uniform-bidir-1.5b/` | Uniform-cell retrospective provenance (no training-time record survives) |
| `artifacts/evaluation/` | Metric B/C/D result JSONs for both cells, verbatim (read its README) |
| `docs/paper.tex`, `docs/paper-draft.md` | The paper (v2.0.0) |
| `docs/figure-data.json` | The plotted numbers behind the figures |
| `docs/history/` | Superseded v1 documents (kept for provenance) |

## Quick Start

```bash
pip install -r requirements.txt

# (optional) regenerate the paper's exact training subset (~75 s, 2.2 GB; see Training data)
python scripts/make_c4_subset.py --n 1000000 --out examples/datasets/c4-en-1m.jsonl

# Fine-tune a pretrained AR model as an MDLM with the structural-frequency gate.
# Gate ON by default (--no-bayesian-mask turns it off). Optimizer defaults match the
# published protocol (lr 1e-5). The paper's runs used Qwen/Qwen2-1.5B-Instruct;
# this is a small smoke configuration. Without --local-dataset the trainer streams
# allenai/c4 (en) from the Hugging Face Hub.
python scripts/mdlm_trainer.py \
    --model Qwen/Qwen2-0.5B-Instruct \
    --bidirectional \
    --max-steps 2000 \
    --batch-size 4 \
    --local-dataset examples/datasets/c4-en-1m.jsonl \
    --output-dir artifacts/mdlm-checkpoint

# Sample from the trained model
python scripts/mdlm_sampler.py \
    --checkpoint artifacts/mdlm-checkpoint/checkpoint \
    --prompt "The capital of France is" \
    --block-size 8 \
    --num-steps 8

# Tests
for t in mdlm_trainer mdlm_sampler mdlm_eval_backend mdlm_elbo_eval; do
  python -m unittest scripts.test_$t || break; done
```

## Training data

The ablation trained on `examples/datasets/c4-en-1m.jsonl`: the **first 1,000,000
records streamed from `allenai/c4` (config `en`, split `train`), in order, with each
text stripped and documents that are blank or shorter than 50 characters dropped** —
999,504 records, 2.21 GB, not redistributed here.

```
sha256  a8c917f3507c6240a70ee63aeff9928391ade0f97b89f1f38245199ea297626c
```

`scripts/make_c4_subset.py` implements that rule. It was written after the fact
(the original job was ad hoc) and then **verified by full regeneration on 2026-12-03:
999,504 lines, the sha256 above, byte-identical (`cmp`) to the file the ablation
trained on.** The Hub dataset is versioned, so a future Hub revision could change the
byte stream; the sha256 is the identity of record.

## Reproducing the Paper's Evaluation

The paper's evidence is four metrics; each is runnable from this repo against the two
ablation checkpoints (see *Checkpoints and run records* below):

1. **Metric C (primary): generative gold-match.**
   `python scripts/score_generative.py` scores both ablation checkpoints against
   `examples/datasets/eval/factual-gold.jsonl` (40 gold-answered prompts, 8 categories).
   Committed results: `artifacts/evaluation/generative-eval.json` (gated 0.950 gold-match
   vs uniform 0.125; uniform collapses to a bare "." on 82.5% of prompts).
2. **Metric B: diffusion-native NELBO.**
   `scripts/run_ablation_elbo.sh` drives `scripts/mdlm_elbo_eval.py` (conditional MDLM
   NELBO over LAMBADA with paired deterministic masks). Committed results:
   `artifacts/evaluation/elbo-{gated,uniform}.json`. **Estimator note:** those two files
   were produced with the weight-capped estimator (`t_min=0.05`, `w_cap=20`). Its bias is
   *low* and **model-dependent** — exactly 2.5% of the NELBO for single-token
   continuations (the dominant LAMBADA case), at most about 2.5% for any length — so it
   is **not an upper bound on the NLL**, contrary to the v2.0.0 paper text. It is also
   not a common factor across the two cells, and not schedule-invariant (under the cap
   the linear and quadratic schedules target different quantities). What does hold: the
   bias is bounded by ~2.5% of the NELBO per cell, so the published 0.61-nat gap exceeds
   the worst-case differential bias (≈ 0.18 nats). `mdlm_elbo_eval.py` now defaults to an
   unbiased importance-sampled estimator (`--estimator unbiased`: `E[estimate] = NELBO`,
   finite variance, standard error reported). The NELBO is an upper bound on the NLL; a
   finite-sample *estimate* of it is not a certified bound. Pass
   `--estimator capped --t-min 0.05 --samples 100` to reproduce the committed numbers.
   `scripts/test_mdlm_elbo_eval.py` pins all of these properties. A re-evaluation with
   the unbiased estimator is in progress and will be added alongside these files.
3. **Metric D: standard benchmarks + LAMBADA-AR.**
   `scripts/run_ablation_eval_ar.sh` re-scores both checkpoints through
   `run_standard_eval.py` → `mdlm_lm_eval_model.py` (lm-eval, causal autoregressive
   log-likelihood via the wrapper's `--scoring ar` mode); `scripts/compare_ablation_significance.py`
   computes the paired z-scores. Committed results: `artifacts/evaluation/ablation-eval-ar-*.json`,
   `artifacts/evaluation/ablation-significance-ar.json`.
4. **The ablation protocol itself.**
   `scripts/run_ablation_cell.sh` is the matched-cell driver (a configured 100,000-step
   budget on one GB10 — 99,999 optimizer steps in fact, since the trainer caps each epoch
   at `max_steps // epochs`; the two cells are identical in every field except the gate).
   For runs made with it, the driver writes an `ablation-manifest.json`; the original
   runs predate that writer, which is why their provenance is retrospective (below).

## Checkpoints and run records

**What is committed, precisely:**

- *Gated cell* — the trainer-serialized `training-config.json`, `training-summary.json`,
  and `training-metrics.jsonl`, plus the artifact interface.
- *Both cells* — a **retrospective** `run-provenance.json` (assembled 2026-12-03 from
  surviving evidence: trainer records, the training log, scheduler state inside each
  checkpoint, checkpoint timestamps, and the launch contract). Each record names its
  evidence and, explicitly, its gaps and inferences. The important gaps: neither cell
  serialized its gate flag (it is established by the launch contract, not by a run
  record), and the **uniform cell has no training-time config, summary, metrics, or
  log**. Execution hosts and the checkpoint transfer are labelled *inferred* — they
  come from the launch script's documented topology, not from a surviving record.
- *Both cells* — the metric B/C/D result JSONs, verbatim, in `artifacts/evaluation/`.

**Not committed:** the checkpoints themselves (two × ~8.7 GB: weights, optimizer and
scheduler state). They are retained in the originating lab's archive and are available
from the author on request.

## Known errata in the v2.0.0 paper text

These sentences in the v2.0.0 paper are inaccurate; they will be corrected in the
next revision. The code and records in this repository are the corrected statement.

1. **"upper bounds" on the NELBO / PPL** (abstract; §5.2 "NELBO upper-bounds the true
   NLL, reported PPLs are upper bounds"; the metric-B table header; Limitations "ELBO
   upper bounds"). The reported NELBOs (3.30 and 3.91 nats/token) were computed with
   the weight-capped estimator, whose expectation for a single-token continuation is
   0.975 × NLL — below the NLL, hence not a bound. The unbiased estimator now shipped
   as the default estimates a genuine bound; corrected numbers will accompany the
   revision. The cap's bias is bounded by ~2.5% of the NELBO per cell, so the published
   0.61-nat gap exceeds the worst-case differential bias (≈ 0.18 nats): the ranking
   survives, but the gap and its z-score will shift, and it is *not* preserved by a
   common factor.
2. **§3.1 "Checkpoints, configs, and run manifests are committed with the evaluation
   [artifacts]."** Exactly one of the three is committed for one cell: the gated cell's
   config and summary. No training-time manifest exists for either run, and the
   uniform cell's training record was not retained. See *Checkpoints and run records*
   for what is committed instead.
3. **The checkpoints are not committed** (same sentence as above); see availability.
4. **§3.1 describes the cosine corruption schedule as having "mean ratio ≈ 0.6" and being
   "applied on top of a 0.15 base token-masking rate."** The trainer implements
   r = 1 − cos(πu/2) for u ~ U(0,1), whose mean is 1 − 2/π ≈ **0.363**, and it
   *replaces* the base rate with that draw (under `--mask-schedule cosine` the 0.15
   argument is not used; the `mask_ratio: 0.15` in the committed run config is nominal).
5. **§5.2 and the abstract read linear-vs-quadratic schedule agreement as implementation
   validation.** Under the weight cap the two schedules target different quantities (for
   a single token, 0.975 vs 0.952 of the CE), so the v2 agreement check compared two
   differently-biased scores. With the unbiased estimator both schedules estimate the
   same NELBO and the check is meaningful; the re-evaluation is run that way.

## The Finding

Training the mask distribution is a **generative-quality lever that decouples from
discriminative quality**: two checkpoints identical except for the token selection rule
are statistically indistinguishable on ARC, HellaSwag, WinoGrande, and MMLU (all
|z| < 0.7) — while one scores 95% and the other 12.5% on factual generation, with the
uniform-mask checkpoint emitting a bare "." as its answer to "The capital of France
is". Standard benchmarks are structurally blind to the failure; it lives entirely in
the generative pathway.

## Citation

See [CITATION.cff](CITATION.cff). It carries the paper's title, version, release date,
author, and concept DOI as deposited on Zenodo (v2.0.0 record
[10.5281/zenodo.24518382](https://doi.org/10.5281/zenodo.24518382)); the preferred
citation uses the concept DOI, which resolves to the latest version.

## License

Code in this repository: Apache-2.0 (see [LICENSE](LICENSE)). The paper itself is
CC-BY-4.0, per its Zenodo deposit.

## Originating Project

This repository is a publication projection spawned from
[Quantizon](https://github.com/Industrial-Algebra/Quantizon), a research laboratory
for diffusion language models. It is refreshed mechanically from a versioned release
contract (`scripts/spawn-paper-release.sh --refresh` in the source repo); files under
`scripts/`, `examples/`, and `artifacts/` are byte-identical to their upstream sources.
