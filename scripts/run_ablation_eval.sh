#!/usr/bin/env bash
# Auto-evaluate the ablation checkpoints once BOTH training cells finish.
# Triggered by the dashboard, e.g.:
#   cargo run -p quantizon-dashboard -- \
#     --on-complete "bash scripts/run_ablation_eval.sh"
#
# Runs on great-attractor (GPU + eval scripts + lm_eval live here):
#   1. rsync the uniform checkpoint from hyperion-proto over the QSFP link,
#   2. evaluate both checkpoints on the 5 standardized benchmarks,
#   3. write reports/ablation-eval-{gated,uniform}.json + a combined comparison.
# The GPU is free at this point because the dashboard only fires --on-complete
# once both cells report "training complete".
set -euo pipefail
cd "$(dirname "$0")/.."
# The node that ran the uniform cell (hyperion-proto in the originating lab, over
# its QSFP link). Deliberately NOT a default: this file is public provenance.
#   REMOTE=<user>@<host> scripts/run_ablation_eval.sh
REMOTE="${REMOTE:?set REMOTE=<user>@<host> -- the node that ran the uniform cell}"
GATED=artifacts/generated/ablation-gated-bidir-1.5b/checkpoint
UNIFORM_LOCAL=artifacts/generated/ablation-uniform-bidir-1.5b/checkpoint
UNIFORM_REMOTE=working/industrial-algebra/Quantizon/artifacts/generated/ablation-uniform-bidir-1.5b/checkpoint
mkdir -p reports

echo "[$(date)] === ablation auto-eval start ==="

echo "[$(date)] rsync uniform checkpoint from hyperion-proto (QSFP)..."
mkdir -p "$(dirname "$UNIFORM_LOCAL")"
rsync -az -e ssh "$REMOTE:$UNIFORM_REMOTE/" "$UNIFORM_LOCAL/"

run_eval () {
  local cell="$1" ckpt="$2"
  if [ ! -d "$ckpt" ]; then
    echo "[$(date)] WARN: $cell checkpoint missing at $ckpt; skipping"
    return
  fi
  echo "[$(date)] evaluating $cell ($ckpt) on MMLU/ARC/HellaSwag/WinoGrande/LAMBADA..."
  python3 scripts/run_standard_eval.py \
    --checkpoint "$ckpt" \
    --label "ablation-${cell}-bidir-1.5b" \
    --output "reports/ablation-eval-${cell}.json"
}

run_eval gated   "$GATED"
run_eval uniform "$UNIFORM_LOCAL"

echo "[$(date)] combining results..."
python3 - <<'PY'
import json
from pathlib import Path

out = {}
for cell in ("gated", "uniform"):
    p = Path(f"reports/ablation-eval-{cell}.json")
    if p.exists():
        d = json.loads(p.read_text())
        out[cell] = {
            "label": d.get("label", cell),
            "primary_metrics": d.get("primary_metrics", {}),
            "elapsed_sec": d.get("elapsed_sec"),
        }
Path("reports/ablation-eval-comparison.json").write_text(json.dumps(out, indent=2))
print("wrote reports/ablation-eval-comparison.json")
for cell, d in out.items():
    print(f"  {cell:8}: {d.get('primary_metrics', {})}")
PY

echo "[$(date)] === ablation auto-eval done ==="
