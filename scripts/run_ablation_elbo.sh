#!/usr/bin/env bash
# Metric B: conditional MDLM NELBO (diffusion-native likelihood) for both cells.
#
# GATED runs BOTH linear and quadratic schedules (schedule-invariance correctness
# check); UNIFORM runs linear only (invariance already validated on gated).
# Then a comparison table is emitted. PPL(NELBO estimate): exp of a finite-sample estimate of the NELBO --
# NOT an upper bound on the true PPL (a finite estimate can fall below the NLL; the v2 runs also
# used the capped estimator, biased low, and bf16; see the README errata).
#
# Run on great-attractor (GB10). ~3h total.
#   nohup bash scripts/run_ablation_elbo.sh > logs/ablation-elbo.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports logs

SAMPLES=${SAMPLES:-100}

echo "[$(date)] === ELBO eval start (samples=$SAMPLES) ==="

echo "[$(date)] --- GATED (linear + quad, invariance check) ---"
python3 scripts/mdlm_elbo_eval.py \
  --checkpoint artifacts/generated/ablation-gated-bidir-1.5b/checkpoint \
  --label gated --samples "$SAMPLES" --batch-schedule \
  --output reports/elbo-gated.json

echo "[$(date)] --- UNIFORM (linear) ---"
python3 scripts/mdlm_elbo_eval.py \
  --checkpoint artifacts/generated/ablation-uniform-bidir-1.5b/checkpoint \
  --label uniform --samples "$SAMPLES" \
  --output reports/elbo-uniform.json

echo "[$(date)] --- comparison ---"
python3 - <<'PY'
import json
g = json.load(open("reports/elbo-gated.json"))
u = json.load(open("reports/elbo-uniform.json"))
gl = g["schedules"]["linear"]["mean_nelbo_per_token"]
ul = u["schedules"]["linear"]["mean_nelbo_per_token"]
import math
print("\n=== MDLM NELBO (metric B) -- LAMBADA, linear schedule ===")
print(f"{'cell':<10} {'per-tok NELBO':>14} {'bits/tok':>8} {'PPL(NELBO est.)':>16}")
for name, r in [("gated", g), ("uniform", u)]:
    s = r["schedules"]["linear"]
    print(f"{name:<10} {s['mean_nelbo_per_token']:>14.4f} {s['bits_per_token']:>8.4f} {s['ppl']:>10.3f}")
gap = gl - ul
print(f"\ngated-uniform per-token NELBO gap = {gap:+.4f}  "
      f"(gated {'lower/better' if gap < 0 else 'HIGHER/worse'})")
if "schedule_invariance" in g:
    si = g["schedule_invariance"]
    print(f"schedule invariance (gated): linear={si['linear']:.4f} quad={si['quad']:.4f} "
          f"rel={si['rel_disagreement']:.3%} -> {'OK' if si['ok'] else 'CHECK'}")
PY

echo "[$(date)] === ELBO eval done ==="
