#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Technical smoke only. These runs are never used in paper tables.
COMMON=(
  --set training.total_environment_steps=8192
  --set training.rollout_steps=64
  --set training.update_epochs=2
  --set training.checkpoint_every_updates=1
  --set environment.num_envs=8
)

rm -rf results/smoke
python experiments/train.py --config configs/base.yaml --config configs/method_clean.yaml \
  --seed 991 --run-dir results/smoke/clean "${COMMON[@]}"
python experiments/evaluate.py --config configs/base.yaml --config configs/method_clean.yaml \
  --checkpoint results/smoke/clean/checkpoint.pt --seed 1991 --episodes 16 \
  --set environment.num_envs=8 --output results/smoke/clean/evaluation.json

python experiments/train.py --config configs/base.yaml --config configs/method_uniform.yaml \
  --seed 992 --run-dir results/smoke/uniform "${COMMON[@]}"
python experiments/evaluate.py --config configs/base.yaml --config configs/method_uniform.yaml \
  --checkpoint results/smoke/uniform/checkpoint.pt --seed 1992 --episodes 16 \
  --set environment.num_envs=8 --output results/smoke/uniform/evaluation.json

echo "Smoke test complete. These outputs are technical only and must not enter paper statistics."
