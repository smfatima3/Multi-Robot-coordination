#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python -m pytest -q
python -m compileall -q src experiments analysis scripts
python experiments/theory_audit.py
python experiments/p0_validate.py
printf 'Static package checks passed.\n'
