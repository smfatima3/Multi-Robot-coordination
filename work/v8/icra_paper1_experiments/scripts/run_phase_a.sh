#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python scripts/gpu_preflight.py
python experiments/calibration_design_check.py

SEEDS="${SEEDS:-$(python - <<'PY'
import yaml
with open('configs/phase_a.yaml', encoding='utf-8') as f:
    print(','.join(str(x) for x in yaml.safe_load(f)['screening_seeds']))
PY
)}"
CALIBRATION_SEEDS="$(python - <<'PYSEEDS'
import yaml
c=yaml.safe_load(open('configs/phase_a.yaml'))['calibration_validation']
print(','.join(map(str, sorted(set(c['fit_seeds']) | set(c['validation_seeds'])))))
PYSEEDS
)"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"

python experiments/theory_audit.py
python experiments/p0_validate.py --require-rware
mkdir -p results/phase_a/{single_layer,allocation_surface,mechanism_controls}/shards

# Train clean screening policies; the Python entrypoint validates checkpoint completion and provenance.
python scripts/parallel_seeds.py --seeds "$CALIBRATION_SEEDS" --jobs-per-gpu "$JOBS_PER_GPU" \
  --log-dir logs/phase_a_clean -- \
  python experiments/train_clean_checked.py --seed {seed}

# RQ1/A1. Frozen-policy single-layer perturbation at equal layer privacy expenditure.
python scripts/parallel_seeds.py --seeds "$CALIBRATION_SEEDS" --jobs-per-gpu "$JOBS_PER_GPU" \
  --log-dir logs/phase_a_a1 -- \
  python experiments/phase_a_single_layer.py --seeds {seed} \
    --summary-path results/phase_a/single_layer/shards/seed_{seed3}.csv
python analysis/merge_csvs.py --input-dir results/phase_a/single_layer/shards \
  --output results/phase_a/single_layer/summary.csv

# RQ1/A2. Fixed-composed-budget allocation surface.
python scripts/parallel_seeds.py --seeds "$CALIBRATION_SEEDS" --jobs-per-gpu "$JOBS_PER_GPU" \
  --log-dir logs/phase_a_a2 -- \
  python experiments/phase_a_allocation_surface.py --seeds {seed} \
    --summary-path results/phase_a/allocation_surface/shards/seed_{seed3}.csv
python analysis/merge_csvs.py --input-dir results/phase_a/allocation_surface/shards \
  --output results/phase_a/allocation_surface/summary.csv
python experiments/validate_surrogates.py
python experiments/select_oracle_allocation.py

# Calibrate random/static timing controls from observed clean episode lengths, without a new rollout.
python experiments/calibrate_schedule_rate.py

# RQ1/A3. Retrained causal controls for privacy allocation, lambda weighting, and timing.
python scripts/parallel_seeds.py --seeds "$SEEDS" --jobs-per-gpu "$JOBS_PER_GPU" \
  --log-dir logs/phase_a_a3 -- \
  python experiments/phase_a_mechanism_controls.py --seeds {seed} \
    --summary-path results/phase_a/mechanism_controls/shards/seed_{seed3}.csv
python analysis/merge_csvs.py --input-dir results/phase_a/mechanism_controls/shards \
  --output results/phase_a/mechanism_controls/summary.csv

# Hard scientific gate. Exit code 2 means NO-GO and Phase B remains prohibited.
python experiments/phase_a_decision.py

echo "Phase A GO. Phase B is now scientifically permitted."
