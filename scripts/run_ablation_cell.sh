#!/usr/bin/env bash
# Clean controlled uniform-vs-gated MDLM ablation: ONE cell per invocation.
#
# Cell config (matches the best prior checkpoint bayes-bidir-1.5b-100k exactly,
# with the masking gate as the ONLY variable):
#   Qwen2-1.5B-Instruct, bidirectional, local C4, cosine schedule, mask_ratio
#   0.15, max_length 256, batch 4, 100000 steps, seed 42.
#
#   CELL=gated       -> structural-frequency gate ON  (trainer default: the RELEASED partial veto,
#                       first 200 IDs + explicit list, 29 IDs -- README erratum 16)
#   CELL=gated-full  -> --structural-gate full      (vocabulary-wide punctuation veto; the
#                       gate the v2 paper DESCRIBES; new experiment, 2026-12-04)
#   CELL=uniform     -> --no-bayesian-mask            (gate OFF, uniform)
#
# Usage:
#   CELL=gated   scripts/run_ablation_cell.sh                # one cell, ~16.5h
#   CELL=uniform scripts/run_ablation_cell.sh
#   SMOKE=1 CELL=gated scripts/run_ablation_cell.sh          # 3-step smoke
#
# Parallel 2-node launch (recommended, ~16.5h wall for the pair):
#   great-attractor:  CELL=gated   scripts/run_ablation_cell.sh
#   hyperion-proto:   CELL=uniform scripts/run_ablation_cell.sh
#
# The trainer's saved config OMITS the gate/attention flags, so this script
# also writes an explicit ablation-manifest.json recording them.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs artifacts/generated

# Prefer miniconda python if it has torch (great-attractor's `python3` is conda;
# hyperion-proto's system python3 lacks torch but ~/miniconda3 has it).
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$HOME/miniconda3/bin/python3" ] && "$HOME/miniconda3/bin/python3" -c "import torch" >/dev/null 2>&1; then
    PYTHON="$HOME/miniconda3/bin/python3"
  else
    PYTHON="python3"
  fi
fi

CELL="${CELL:-both}"
STEPS="${STEPS:-100000}"
if [ "${SMOKE:-0}" = "1" ]; then STEPS=3; echo "*** SMOKE MODE: ${STEPS} steps ***"; fi
case "$CELL" in
  gated|uniform|gated-full|both) : ;;
  *) echo "CELL must be gated|uniform|gated-full|both (got '$CELL')"; exit 1 ;;
esac

MODEL=Qwen/Qwen2-1.5B-Instruct
DATA=examples/datasets/c4-en-1m.jsonl
COMMON=(
  --model "$MODEL"
  --local-dataset "$DATA"
  --bidirectional
  --mask-schedule cosine
  --mask-ratio 0.15
  --max-length 256
  --batch-size 4
  --learning-rate 1e-5
  --weight-decay 0.01
  --grad-clip-norm 1.0
  --warmup-steps 100
  --max-steps "$STEPS"
  --seed 42
  --overwrite
)

run_cell () {
  local name="$1"; shift
  local extra=("$@")
  local out="artifacts/generated/$name"
  local log="logs/${name}.log"
  local gate="gated"; local a
  for a in "${extra[@]}"; do [ "$a" = "--no-bayesian-mask" ] && gate="uniform"; [ "$a" = "--structural-gate" ] && gate="gated-full"; done

  echo "=================================================================="
  echo "[$(date)] cell: $name  (gate=$gate, attention=bidirectional, steps=$STEPS)"
  echo "  host:   $(hostname)"
  echo "  output: $out"
  echo "  log:    $log"
  echo "=================================================================="
  nohup "$PYTHON" -u scripts/mdlm_trainer.py "${COMMON[@]}" "${extra[@]}" \
    --output-dir "$out" --log-file "$log" > "logs/${name}.stdout" 2>&1 &
  local pid=$!
  echo "launched trainer pid $pid; tail -f $log"

  # Wait for it so the manifest is written after completion (and so this script
  # can report success). For background fire-and-forget, call with BG=1.
  if [ "${BG:-0}" != "1" ]; then
    if wait "$pid"; then
      write_manifest "$name" "$gate" "$out" "$STEPS"
      echo "[$(date)] OK: $name"
    else
      echo "[$(date)] FAILED: $name (see $log)"; exit 1
    fi
  else
    # background mode: write a preliminary manifest now, finalize on completion
    write_manifest "$name" "$gate" "$out" "$STEPS"
    echo "(background; manifest written preliminarily)"
  fi
}

write_manifest () {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import datetime, json, os, socket, sys
name, gate, out, steps = sys.argv[1:5]
manifest = {
    "ablation_cell": name, "gate": gate, "attention": "bidirectional",
    "base_model": "Qwen/Qwen2-1.5B-Instruct",
    "dataset": "examples/datasets/c4-en-1m.jsonl",
    "mask_schedule": "cosine", "mask_ratio": 0.15, "max_length": 256,
    "batch_size": 4, "effective_batch": 4, "learning_rate": 1e-5,
    "weight_decay": 0.01, "warmup_steps": 100, "max_steps": int(steps), "seed": 42,
    "host": socket.gethostname(),
    "only_difference_vs_sibling": (
        "--no-bayesian-mask (gate OFF)" if gate == "uniform" else
        "--structural-gate full (vocabulary-wide punctuation veto; the released gated cell used the v2 partial veto)" if gate == "gated-full" else
        "(none; structural-frequency gate ON by default = the v2 partial veto)"),
    "recorded_utc": datetime.datetime.utcnow().isoformat() + "Z",
}
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "ablation-manifest.json"), "w") as fh:
    json.dump(manifest, fh, indent=2)
print("wrote", os.path.join(out, "ablation-manifest.json"))
PY
}

case "$CELL" in
  gated)   run_cell ablation-gated-bidir-1.5b ;;
  gated-full) run_cell ablation-gated-full-bidir-1.5b --structural-gate full ;;
  uniform) run_cell ablation-uniform-bidir-1.5b --no-bayesian-mask ;;
  both)    run_cell ablation-gated-bidir-1.5b
           run_cell ablation-uniform-bidir-1.5b --no-bayesian-mask ;;
esac
echo "[$(date)] done."
