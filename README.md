# Don't Mask That Period: Structural-Frequency Masking for Causal Masked Diffusion Language Models

Reproduction code for the paper: **"Don't Mask That Period: Structural-Frequency
Masking for Causal Masked Diffusion Language Models"** (Justin Elliott Cobb,
Industrial Algebra, 2026).

> **Paper (deposit of record):** [10.5281/zenodo.24508859](https://doi.org/10.5281/zenodo.24508859)
> (concept DOI — resolves to the latest version; v2.0.0 deposited 2026-11-25)

This repository contains the code, data, and evaluation artifacts needed to
reproduce the paper's results: fine-tuning a pretrained autoregressive language
model as a masked diffusion language model (MDLM) with a **structural-frequency
mask gate** (never mask punctuation; mask rare tokens more), and the evaluation
protocol that shows the gate is a generative-quality lever while leaving
standard benchmarks statistically unchanged.

**Naming note:** the trainer's `--bayesian-mask` flag and a few internal comments
predate the v2 revision, which renamed the method (the gate is a binary
structural-frequency product, not a Bayesian mechanism). The flag name is kept
for command compatibility with the published runs.

## Repository Layout

| Path | Purpose |
|------|---------|
| `scripts/mdlm_trainer.py` | Fine-tune an AR model as MDLM (structural-frequency gate) |
| `scripts/mdlm_sampler.py` | Sample from MDLM (token / block / critic modes) |
| `scripts/mdlm_eval_backend.py` | lm-eval backend for AR-style benchmark scoring |
| `scripts/score_generative.py` | **Scorer for the paper's primary evidence** (metric C) |
| `scripts/mdlm_elbo_eval.py` | Diffusion-native NELBO evaluation (metric B) |
| `scripts/compare_ablation_significance.py` | Paired two-sample significance (metric D) |
| `scripts/run_ablation_cell.sh` | One matched ablation cell (the released protocol) |
| `scripts/run_ablation_cell.sh` | The matched-cell driver (portable protocol) |
| `scripts/run_ablation_elbo.sh`, `run_ablation_eval_ar.sh` | Metric B / D eval drivers |
| `scripts/run_ablation_eval.sh`, `run_standard_eval.py` | Lab automation record (dual-node QSFP; provenance, not portable) + its eval entrypoint |
| `examples/datasets/eval/factual-gold.jsonl` | **The 40-prompt gold-answered set** (primary evidence) |
| `examples/datasets/prompts-expanded.jsonl` | The v1 50-prompt set (secondary, superseded) |
| `docs/paper.tex`, `docs/paper-draft.md` | The paper (v2) |
| `docs/figure-data.json` | The plotted numbers behind the figures |
| `artifacts/ablation-*-bidir-1.5b/` | Gated-cell run record (config, summary, metrics) |
| `artifacts/evaluation/` | Metric B/C/D result JSONs for both cells |
| `docs/history/` | Superseded v1 documents (kept for provenance) |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download training data (C4 subset)
./scripts/download_c4_5m.sh

# Train a structural-frequency-masked MDLM from a pretrained AR model
# (defaults match the published protocol: lr 1e-5)
python scripts/mdlm_trainer.py \
    --model-name Qwen/Qwen2.5-0.5B-Instruct \
    --bayesian-mask \
    --bidirectional \
    --epochs 1 \
    --batch-size 4 \
    --output-dir artifacts/mdlm-checkpoint

# Sample from the trained model
python scripts/mdlm_sampler.py \
    --checkpoint artifacts/mdlm-checkpoint/checkpoint \
    --prompt "The capital of France is" \
    --block-size 8 \
    --num-steps 8
```

## Reproducing the Paper's Evaluation

The paper's evidence is four metrics; each is runnable from this repo:

1. **Metric C (primary): generative gold-match.**
   `python scripts/score_generative.py` scores both ablation checkpoints
   against `examples/datasets/eval/factual-gold.jsonl` (40 gold-answered
   prompts, 8 categories). The committed results are in
   `artifacts/evaluation/generative-eval.json` (gated 0.950 gold-match vs
   uniform 0.125; uniform collapses to a bare "." on 82.5% of prompts).
2. **Metric B: diffusion-native NELBO.**
   `scripts/run_ablation_elbo.sh` drives `scripts/mdlm_elbo_eval.py`
   (conditional MDLM NELBO over LAMBADA with paired deterministic masks).
   Committed results: `artifacts/evaluation/elbo-{gated,uniform}.json`.
3. **Metric D: standard benchmarks + LAMBADA-AR.**
   `scripts/run_ablation_eval_ar.sh` re-scores both checkpoints with
   `mdlm_eval_backend.py`; `scripts/compare_ablation_significance.py`
   computes the paired z-scores. Committed results:
   `artifacts/evaluation/ablation-eval-ar-*.json`,
   `artifacts/evaluation/ablation-significance-ar.json`.
4. **The ablation protocol itself.**
   `scripts/run_ablation_cell.sh` is the matched-cell driver (100k steps,
   one GB10, identical in every field except the gate).

**Checkpoints:** the two 100k-step ablation checkpoints (~8.7 GB each) are
retained in the originating lab's archive and are available from the author
on request; the gated cell's config, training summary, and metrics, and both
cells' evaluation results, are committed here.

## The Finding

Training the mask distribution is a **generative-quality lever that decouples
from discriminative quality**: two checkpoints identical except for the token
selection rule are statistically indistinguishable on ARC, HellaSwag,
WinoGrande, and MMLU (all |z| < 0.7) — while one scores 95% and the other
12.5% on factual generation, with the uniform-mask checkpoint emitting a
bare "." as its answer to "The capital of France is". Standard benchmarks
are structurally blind to the failure; it lives entirely in the generative
pathway.

## Citation

See [CITATION.cff](CITATION.cff) — it mirrors the Zenodo deposit of record.

## License

Apache-2.0. See [LICENSE](LICENSE).

## Originating Project

This repository is a publication projection spawned from
[Quantizon](https://github.com/Industrial-Algebra/Quantizon),
a research laboratory for diffusion language models. The projection is
refreshed mechanically from a versioned release contract
(`scripts/spawn-paper-release.sh --refresh` in the source repo).
