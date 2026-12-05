#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p results/environment
python -m pip freeze | sort > results/environment/pip_freeze.txt
python - <<'PY'
import json, platform, sys
from pathlib import Path
try:
    import torch
    cuda = torch.cuda.is_available()
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else []
    torch_version = torch.__version__
except Exception:
    cuda = False
    devices = []
    torch_version = None
payload = {
    'python': sys.version,
    'platform': platform.platform(),
    'torch': torch_version,
    'cuda_available': cuda,
    'cuda_devices': devices,
}
Path('results/environment/runtime.json').write_text(json.dumps(payload, indent=2, sort_keys=True))
PY
printf 'Environment captured under results/environment/.\n'
