#!/usr/bin/env bash
set -euo pipefail
# External baseline wrapper. Review BASELINE_STATUS.md before paper use.
: "${EPYMARL_DIR:?Set EPYMARL_DIR to the reviewed pinned EPyMARL checkout}"
ENV_KEY="${ENV_KEY:-rware:rware-small-4ag-v2}"
TIME_LIMIT="${TIME_LIMIT:-500}"
SEED="${SEED:-0}"
T_MAX="${T_MAX:-2000000}"
ALGORITHMS="${ALGORITHMS:-mappo ippo}"

cd "$EPYMARL_DIR"
CURRENT_REF="$(git describe --always --tags --dirty)"
printf 'EPyMARL checkout: %s\n' "$CURRENT_REF"

for alg in $ALGORITHMS; do
  python src/main.py --config="$alg" --env-config=gymma with \
    env_args.time_limit="$TIME_LIMIT" \
    env_args.key="$ENV_KEY" \
    t_max="$T_MAX" \
    seed="$SEED"
done
