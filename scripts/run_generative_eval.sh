#!/usr/bin/env bash
# Metric C (the paper's primary evidence), end to end: sample both ablation
# checkpoints on the 40-prompt gold-answered set, then score.
#
# PROTOCOL (recovered 2026-12-03 by a settings grid, reports/generative-grid.json; reproduces
# the v2 record's SCORES in bf16 -- gated 0.950 / uniform 0.125 gold-match, 0.025 / 0.825
# collapse; the v2 generations themselves are not token-identical, mean length 3.2 vs
# 3.475, so the historical command is not established):
#   greedy decoding, left-to-right sequential unmasking, early stopping,
#   --max-new-tokens 8, --num-steps 16.
# The generation budget is PART OF THE PROTOCOL: the score is 0.950 for budgets 3/4/8 at
# 8/16/32 steps and for 16 at 16/32 steps, but at the sampler's default of 64 the denoising
# trajectory changes (more masked positions in context) and gated gold-match is 0.70-0.775.
# The v2 command was never recorded; this script is that record.
#
# DTYPE=float32 is the reference for new numbers. The bidirectional forward of these
# checkpoints is numerically UNSTABLE in bf16 (identical input -> token CE differing by
# tens of percent across attention kernels and batch shapes); fp32 is kernel/batch-
# invariant. Metric C's headline is robust to this (fp32: gated 0.975, uniform 0.125);
# metric B's absolute numbers are not.
#
# Usage:
#   DTYPE=float32 scripts/run_generative_eval.sh          # reference run (~1 min)
#   DTYPE=bf16   scripts/run_generative_eval.sh          # reproduces the v2 record
#   ORACLE=1 DTYPE=float32 scripts/run_generative_eval.sh   # + oracle PPL judge
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports
DTYPE=${DTYPE:-float32}
MNT=${MNT:-8}
NS=${NS:-16}
ORACLE=${ORACLE:-0}

for cell in gated uniform; do
  echo "[$(date)] sampling $cell (max-new-tokens=$MNT, num-steps=$NS, dtype=$DTYPE)"
  python3 scripts/mdlm_sampler.py \
    --checkpoint "artifacts/generated/ablation-$cell-bidir-1.5b/checkpoint" \
    --prompts-file examples/datasets/eval/factual-gold.jsonl \
    --max-new-tokens "$MNT" --num-steps "$NS" --dtype "$DTYPE" \
    --output "reports/generations-$cell-$DTYPE.json"
done

oracle_flag=(--no-oracle)
[ "$ORACLE" = "1" ] && oracle_flag=()
python3 scripts/score_generative.py \
  --prompts examples/datasets/eval/factual-gold.jsonl \
  --gated "reports/generations-gated-$DTYPE.json" \
  --uniform "reports/generations-uniform-$DTYPE.json" \
  "${oracle_flag[@]}" \
  --output "reports/generative-eval-$DTYPE.json"
echo "[$(date)] wrote reports/generative-eval-$DTYPE.json (+ reports/generations-{gated,uniform}-$DTYPE.json)"
