#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python scripts/gpu_preflight.py

python - <<'PY'
import json
from pathlib import Path
p=Path('results/phase_a/decision.json')
if not p.exists():
    raise SystemExit('Missing results/phase_a/decision.json. Run Phase A first.')
if not json.loads(p.read_text()).get('passed', False):
    raise SystemExit('Phase A decision is NO-GO. Phase B is prohibited until the science is redesigned.')
PY
[[ -f generated_configs/method_derived.yaml ]] || { echo "Missing derived allocation." >&2; exit 2; }
[[ -f generated_configs/oracles/oracle_index.json ]] || { echo "Missing Phase A oracle index." >&2; exit 2; }

SEEDS="${SEEDS:-$(python - <<'PY'
import yaml
with open('configs/phase_b.yaml', encoding='utf-8') as f:
    d=yaml.safe_load(f)
seeds=sorted(set(int(x) for x in d['frontier_seeds']) | set(int(x) for x in d['critical_seeds']))
print(','.join(str(x) for x in seeds))
PY
)}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
mkdir -p results/phase_b/frontier/shards

# Each seed process preserves its predeclared frontier/critical membership.
python scripts/parallel_seeds.py --seeds "$SEEDS" --jobs-per-gpu "$JOBS_PER_GPU" \
  --log-dir logs/phase_b -- \
  python experiments/phase_b_frontier.py --seed {seed} \
    --summary-path results/phase_b/frontier/shards/seed_{seed3}.csv "$@"
python analysis/merge_csvs.py --input-dir results/phase_b/frontier/shards \
  --output results/phase_b/frontier/summary.csv
python analysis/confirmatory_report.py
python experiments/phase_b_decision.py
