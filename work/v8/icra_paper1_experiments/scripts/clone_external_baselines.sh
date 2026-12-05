#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/external}"
EPYMARL_REF="${EPYMARL_REF:-v2.0.0}"
mkdir -p "$DEST"
cd "$DEST"

if [[ ! -d epymarl/.git ]]; then
  git clone https://github.com/uoe-agents/epymarl.git epymarl
fi
git -C epymarl fetch --tags --quiet
git -C epymarl checkout "$EPYMARL_REF"
printf 'EPyMARL ref: '; git -C epymarl describe --always --tags --dirty
printf 'EPyMARL commit: '; git -C epymarl rev-parse HEAD

# DPMAC is cloned for source inspection only. There is no native RWARE adapter in
# this package, so this script must not be treated as a DPMAC reproduction.
if [[ "${CLONE_DPMAC_REFERENCE:-0}" == "1" ]]; then
  if [[ ! -d dpmac/.git ]]; then
    git clone https://github.com/CANVOLCANO/DPMAC.git dpmac
  fi
  printf 'DPMAC reference commit: '; git -C dpmac rev-parse HEAD
fi
