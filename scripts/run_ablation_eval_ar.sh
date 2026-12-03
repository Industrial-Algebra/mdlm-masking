#!/usr/bin/env bash
# AR (true-autoregressive) re-score of the ablation checkpoints.
#
# Resolves the masked-span pseudo-likelihood (PL) scoring confound: under PL
# the MC benchmarks sat at chance because the continuation is masked (the model
# never conditions on the proposed answer). AR scoring feeds the REAL
# continuation and sums log p(t_i | ctx, t_{<i}) -- the proper MC scorer.
#
# Run on great-attractor (GPU + eval scripts + both checkpoints local).
#   nohup bash scripts/run_ablation_eval_ar.sh > logs/ablation-ar-eval.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports

echo "[$(date)] === AR re-score start (both cells, 5 benchmarks, +denoise acc) ==="

for cell in gated uniform; do
  ckpt="artifacts/generated/ablation-${cell}-bidir-1.5b/checkpoint"
  if [ ! -d "$ckpt" ]; then
    echo "[$(date)] WARN: $cell checkpoint missing at $ckpt; skipping"
    continue
  fi
  echo "[$(date)] AR eval: $cell ($ckpt)"
  python3 scripts/run_standard_eval.py \
    --checkpoint "$ckpt" \
    --label "ablation-${cell}-ar" \
    --scoring ar \
    --output "reports/ablation-eval-ar-${cell}.json"
done

echo "[$(date)] === AR re-score done ==="
