#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python scripts/gpu_preflight.py

python - <<'PY'
import json
from pathlib import Path
p=Path('results/phase_b/decision.json')
if not p.exists():
    raise SystemExit('Missing results/phase_b/decision.json. Run Phase B and its confirmatory gate first.')
if not json.loads(p.read_text()).get('passed', False):
    raise SystemExit('Phase B decision is NO-GO. Phase C is prohibited until the scientific claim is revised.')
PY

python - <<'PY'
import json
from pathlib import Path
p=Path('results/phase_a/decision.json')
if not p.exists() or not json.loads(p.read_text()).get('passed', False):
    raise SystemExit('Phase A GO decision is required before Phase C.')
PY
[[ -f generated_configs/method_derived.yaml ]] || { echo "Missing derived allocation." >&2; exit 2; }

SEEDS="${SEEDS:-$(python - <<'PY'
import yaml
with open('configs/phase_c.yaml', encoding='utf-8') as f:
    print(','.join(str(x) for x in yaml.safe_load(f)['seeds']))
PY
)}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
mkdir -p results/phase_c/generalization/shards

# Phase C is zero-shot: it evaluates frozen Phase B policies and allocations only.
python scripts/parallel_seeds.py --seeds "$SEEDS" --jobs-per-gpu "$JOBS_PER_GPU" \
  --log-dir logs/phase_c -- \
  python experiments/phase_c_generalization.py --seeds {seed} \
    --summary-path results/phase_c/generalization/shards/seed_{seed3}.csv "$@"
python analysis/merge_csvs.py --input-dir results/phase_c/generalization/shards \
  --output results/phase_c/generalization/summary.csv
