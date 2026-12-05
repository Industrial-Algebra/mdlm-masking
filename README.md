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
(never mask the common punctuation tokens — a *partial* veto, erratum 16; mask rare tokens
more), and the evaluation protocol that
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
| `scripts/run_generative_eval.sh` | **Metric C end to end**: samples both checkpoints with the paper's protocol and scores them |
| `scripts/test_*.py` | Unit tests for the trainer, sampler, eval backend, and NELBO estimator |
| `examples/datasets/eval/factual-gold.jsonl` | **The 40-prompt gold-answered set** (primary evidence) |
| `examples/datasets/prompts-expanded.jsonl` | The v1 50-prompt set (secondary, superseded) |
| `artifacts/ablation-gated-bidir-1.5b/` | Gated-cell run record: trainer config, summary, metrics, retrospective provenance |
| `artifacts/ablation-uniform-bidir-1.5b/` | Uniform-cell retrospective provenance (no training-time record survives) |
| `artifacts/evaluation/` | Metric B/C/D result JSONs for both cells, verbatim (read its README); metric C's generations in both precisions |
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

# Sample from the trained model (the paper's protocol for metric C: a budget of 8 new tokens)
python scripts/mdlm_sampler.py \
    --checkpoint artifacts/mdlm-checkpoint/checkpoint \
    --prompt "The capital of France is" \
    --max-new-tokens 8 \
    --num-steps 16 \
    --dtype float32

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
   `scripts/run_generative_eval.sh` samples both ablation checkpoints on
   `examples/datasets/eval/factual-gold.jsonl` (40 gold-answered prompts, 8 categories)
   with the paper's protocol — greedy, left-to-right unmasking, early stopping,
   **`--max-new-tokens 8 --num-steps 16`** — and scores them. The generation budget is
   part of the protocol (the sampler's default of 64 changes the denoising trajectory and
   drops gated gold-match to 0.725); the v2 command was never recorded, and this driver is
   now that record. Committed: `artifacts/evaluation/generative-eval.json` (the v2 record:
   gated 0.950 gold-match vs uniform 0.125; uniform emits a bare "." on 82.5% of prompts),
   `generative-eval-bf16.json` (reproducing its headline and per-category scores — not
   token-for-token; see erratum 7), `generative-eval-float32.json`
   (the precision reference: gated 0.975, uniform 0.125), and the generations behind both.
2. **Metric B: diffusion-native NELBO.**
   `scripts/run_ablation_elbo.sh` drives `scripts/mdlm_elbo_eval.py` (conditional MDLM
   NELBO over LAMBADA with paired deterministic masks). Committed results:
   `artifacts/evaluation/elbo-{gated,uniform}.json`. **Estimator note:** those two files
   were produced with the weight-capped estimator (`t_min=0.05`, `w_cap=20`). Its bias is
   *low* and **model-, schedule- and pattern-dependent**: for a single-token continuation
   2.500% of the NELBO under the linear schedule and 4.836% under the quadratic; for a
   two-token continuation 4.92% on single-mask patterns but 0.083% on the fully-masked
   pattern (linear). On sparsely-masked patterns the loss grows with the continuation
   length (single-mask: 4.9% at two tokens, 7.3% at three, 21.6% at ten); the aggregate
   depends on how each model's cross-entropy is spread over co-masking patterns. So it is
   **not an upper bound on the NLL**, contrary to the v2.0.0 paper text; **not a common
   factor across the two cells or across schedules** (two tokens with single-mask CE 100 and
   double-mask CE 0.01 lose 4.9%, not 2.5%; the same single token loses 4.8% under the
   quadratic schedule, not 2.5%); and **not schedule-invariant** under the cap (the linear
   and quadratic schedules target different quantities). No unconditional bound on the
   *differential* bias exists, so the v2 scores
   do not by themselves certify the ranking. **The unbiased re-evaluation does** (fp32,
   per-example stratified grids, 5153 examples, S = 100; `artifacts/evaluation/unbiased/`):
   gated **3.2932** nats/token (example-cluster SE 0.0391; Monte-Carlo SE 0.0095) against
   uniform **3.8754** (0.0399; 0.0105) — a gap of **−0.5821, z = −10.4**. The ranking
   stands; the magnitudes moved. In bf16 the same estimator gives 3.4313 / 4.0575: bf16
   *inflates* both cells (+0.138 gated, +0.182 uniform) while the cap *deflated* them, so
   the v2 figure of 3.2995 for the gated cell was two errors partly cancelling. With the
   unbiased estimator the quadratic schedule gives 3.2687 for gated fp32 — 0.74% below the
   linear schedule, within 1.7 Monte-Carlo standard errors: the estimator is
   schedule-invariant as an estimator, and the +4.6% of erratum 8 was the shared grid's
   quadrature error under the cap. (4.751 / 5.591 bits per token; 0.898 / 1.056 bits per
   character.)
   `mdlm_elbo_eval.py` now defaults to an unbiased importance-sampled estimator
   (`--estimator unbiased`: `E[estimate] = NELBO`, finite variance). The NELBO is an upper
   bound on the NLL; a finite-sample *estimate* of it is not a certified bound.
   **Standard errors:** v2 drew the 100 sampling times once and shared them across all
   5153 examples, so the across-example standard errors omit the time grid's own
   integration error — a common factor of several percent (for seed 1337 the shared linear
   grid puts a constant-CE estimate at 0.940 with the unbiased estimator, 0.967 with the
   capped one). The evaluator now draws a stratified grid *per example*, so the grid's
   error averages across examples instead of being a common factor. Two standard errors
   are reported, and they are different quantities: `se` is the **example-cluster** SE of
   the reported token-weighted ratio (across-example dispersion; v2's bootstrap SE was for
   a different estimand, erratum 8) and `se_monte_carlo` is the **within-example
   Monte-Carlo error** of the ratio on this benchmark (successive-differences estimator
   for the stratified grid — 1.02× the true variance in simulation, where `sd²/S` is
   1.13×, reported separately as `se_monte_carlo_conservative`; zero for deterministic
   estimates, where the cluster SE is not; not available under a shared grid). To
   replay the v2 *experiment* — its estimator *and* its shared grid — pass
   `--estimator capped --t-min 0.05 --samples 100 --time-grid shared-v2 --dtype bf16`.
   That reproduces the capped objective (0.975 × CE for a single token), not necessarily
   the committed realization: those numbers were computed in bf16, whose bidirectional
   forward is not kernel-invariant (erratum 6).
   `scripts/test_mdlm_elbo_eval.py` pins all of these properties. **Precision note:** the v2
   numbers were also computed in bf16, in which these checkpoints' bidirectional forward is
   numerically unstable (erratum 6). The re-evaluation therefore runs with
   `--estimator unbiased --dtype float32` and will be added alongside these files.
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
   revision. The cap's bias depends on the schedule and the mask-pattern profile (2.5% /
   4.8% for a single token under the linear / quadratic schedule; 4.9% vs 0.08% on the
   single- vs fully-masked patterns of a two-token continuation), and it is *not* a common
   factor across the two cells or across schedules, so the v2
   scores do not by themselves certify the ranking — the unbiased re-evaluation (in
   progress) will. The gap and its z-score will shift.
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
6. **Metric B's absolute numbers were computed in bf16** (the paper states the training
   precision, bfloat16, and is silent on evaluation precision). In bf16 these checkpoints'
   *bidirectional* forward is numerically unstable — for one fixed masked input
   (`scripts/precision_probe.py`; results in `artifacts/evaluation/precision-probe/`) the
   token cross-entropy ranges over 4.33–6.90 (gated) and 1.78–10.04 (uniform) across
   attention kernels and batch shapes, where fp32 gives 6.306 and 13.94 (spread ≤ 0.02%).
   Per-example NELBO errors (10th/90th percentiles −52%/+164% gated, −35%/+58% uniform)
   mostly cancel in aggregate: over 60 LAMBADA examples fp32 shifts the capped NELBO by
   −5.2% (gated) and +0.8% (uniform) — opposite directions. The causal forward deviates by
   +1.3…+4.9% (gated) and −2.6…+3.8% (uniform) in bf16 on the same input; metric D (causal AR
   scoring) has *not* been re-scored in fp32. Metric C's headline is robust (fp32: gated
   0.975, uniform 0.125) — its sampler runs the causal forward (erratum 10).
7. **Metric C's generation budget (`--max-new-tokens 8`) is part of the protocol** but is
   stated nowhere in the paper. The v2 command was never recorded and its generation files
   were not kept, so the v2 record was unreproducible from the repository. With
   `--max-new-tokens 8 --num-steps 16` the headline and per-category scores are reproduced
   (`artifacts/evaluation/generative-eval-bf16.json`), but the generations are *not*
   token-identical (mean length 3.2 vs 3.475 gated, 1.325 vs 1.375 uniform), so the
   historical invocation is not established (a budget of 16 with ≥ 16 steps gives mean
   length 3.5 — probably what v2 used). The score is 0.950 for every budget in {3, 4, 8}
   at 8/16/32 steps and for 16 at 16/32 steps (0.700 at 8 steps); at the sampler's default
   of 64 it is 0.70–0.775 depending on steps, with mean lengths of 13–25 tokens
   (`artifacts/evaluation/generative-grid.json`, from `scripts/generative_grid.py`).
8. **The standard errors do not describe the reported estimate.** v2 drew its 100 sampling
   times once and shared them across all examples, so the per-example bootstrap SEs omit
   the time grid's integration error, which is common to every example. With the v2
   estimator and seed the shared grid shifts a constant-CE estimate by −0.9% under the
   linear schedule (0.9667 vs its own expectation 0.975) and **+4.6%** under the quadratic
   (0.9950 vs 0.9516 — an earlier version of this erratum divided by the linear target and
   said +2.0%); across seeds its SD is 1.5% and 5.9%, each relative to its own expectation. The SEs are, in addition, those
   of the *unweighted* mean of per-example values, while the reported NELBO is the
   token-weighted ratio Σ NELBOᵢ / Σ Kᵢ — a different estimand once continuation lengths
   differ (mean 1.26 tokens here). Read the paper's SEs as across-example dispersion of a
   related quantity, not as the total error of the reported number. The evaluator now
   reports the example-cluster SE of the ratio (`se_method` in the JSON).
9. **Capital prompts: 12, not 8.** Table 1's caption ("8/8 capital-city prompts") and §5.1
   ("all eight capital prompts") contradict the per-category line in the same section
   (capitals n = 12). The gold set has 12 capital prompts; uniform emits a bare period on
   12/12.
10. **The attention regime is described inconsistently, and metrics B and C used different
    ones.** §1 and §3.1 ("bidirectional training, causal inference"; "bidirectional training
    attention with causal inference-time attention") and §5.5's "Attention regime" item
    ("bidirectional training with causal inference") are contradicted by §3.4's "no right
    context at training time": the
    released protocol trains both cells with **bidirectional** attention
    (`bidirectional_forward` in `scripts/mdlm_trainer.py`). At inference, the generative
    sampler (metric C) does use the model's native **causal** attention, as stated — but the
    NELBO / pseudo-likelihood evaluation (metric B, and the lm-eval PL mode) runs the
    **bidirectional** forward (`bidir=True`, 4D non-causal mask; `mdlm_lm_eval_model.py`, and
    the `[elbo]` log line). Metrics B and C were therefore computed under different
    attention regimes, which the paper does not say. The re-evaluation keeps metric B
    bidirectional (the v2 protocol); a causal-attention NELBO would be a different quantity
    and has not been computed.
11. **99,999 optimizer steps, not 100,000.** §1 ("a matched 100k-step ablation"), §3.1
    ("100k steps"; "100{,}000 optimizer steps") and the run descriptions overstate the
    completed count by one: the trainer caps each of three epochs at 33,333 steps and the
    scheduler's `_step_count` includes its initialization step
    (`artifacts/ablation-*/run-provenance.json`, `optimizer_steps_completed: 99999`).
12. **The NELBO gap's significance and cap-robustness are asserted, not shown.** §5's
    preamble defines `z` from "per-example bootstrap standard errors" with |z| ≥ 2 "significant"
    and the Limitations say of the NELBO numbers "Differences and their significance are
    valid; ... A variance cap (w ≤ 20) biases absolute NELBO down slightly; the gap is
    cap-robust." Those standard errors were for a different estimand and omitted the shared
    time-grid error (erratum 8), so the z-scores are not the uncertainty of the reported
    numbers; and no bound on the differential cap bias exists (erratum 1), so "cap-robust"
    is unsupported. (Metric D's caption "differences significant" rests on lm-eval's
    bootstrap SEs, which have no time grid and are not affected by erratum 8.) The
    re-evaluation reports the example-cluster and Monte-Carlo standard errors of the ratio
    and will settle the gap directly.
13. **The frequency-gate worked example is false.** §4.3 ("Frequency Gate") says "``the'' (count ~10⁷)
    receives ≈ 0.14; ``Paris'' (count ~10³) receives ≈ 0.85." The implemented gate is
    `w(t) = 1 / (1 + ln(count(t) + 1))` (`build_token_weights` in
    `scripts/mdlm_trainer.py`), which gives **0.058** and **0.126**. The direction is right
    (common tokens masked less) but the two figures are not consistent with any single
    formula (0.14 is 1/log₁₀(10⁷); 0.85 is 1 − 1/ln(10³)), and the gate's effective range is
    much narrower than the text implies.
14. **"bpc" is bits per token, not per character.** The §5.2 table reports "bpc" 4.76 / 5.64
    (and the v2 JSON field `bpc` holds the same): those are NELBO/ln 2, i.e. **bits per
    token**. Bits per *character* over the scored LAMBADA continuations (1.26 tokens, 6.67
    characters each, leading space included) is **0.900 / 1.066**. The new outputs name both
    (`bits_per_token`, `bits_per_character`).
15. **Two prose overstatements about metric C.** §3.2 says uniform emits a bare period
    "regardless of prompt"; it does so on 33/40 (82.5%), as Table 1 itself reports. §6.2 says
    early stopping yields "1–3-token factual answers"; in the gated reproduction 10 of the 38
    matched answers exceed three tokens (lengths 2–8; mean 3.2).
16. **The structural gate is a partial veto, not a vocabulary-wide one.** §4.1's table says
    `s(t) = 0 if t ∈ punctuation` ("Periods never masked") and §4.2 says "any token decoding
    to a string starting with punctuation is excluded". The implementation
    (`build_skip_token_ids`, `scripts/mdlm_trainer.py`) scans only token IDs 0–199 plus a
    short explicit list of punctuation strings and the special tokens — 29 protected IDs in
    all. With the checkpoints' tokenizer, 6,141 tokens decode to a string starting with a
    period and **6,140 of them are maskable**, including `.\n` (624), ` .` (659), `..` (496)
    and `...` (1112); the bare `.` (13) and the space token are protected, which covers most
    sentence ends in the training text. The checkpoints were trained with this gate; the
    description must say what it is, and any v3 claim about "never masking periods" is a
    claim about those 29 IDs.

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
