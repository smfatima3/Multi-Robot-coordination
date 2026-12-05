from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic_torch: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)


def git_commit(root: str | Path = ".") -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(root),
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
    except Exception:
        return None



def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

def source_hash() -> str:
    import hashlib
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for folder in ("src", "experiments", "analysis"):
        for path in sorted((root / folder).rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def runtime_manifest(seed: int, cfg: dict[str, Any], root: str | Path = ".") -> dict[str, Any]:
    cuda_name = None
    if torch.cuda.is_available():
        cuda_name = torch.cuda.get_device_name(torch.cuda.current_device())
    return {
        "timestamp_unix": time.time(),
        "seed": seed,
        "git_commit": git_commit(root),
        "source_sha256": source_hash(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": cuda_name,
        "numpy": np.__version__,
        "gymnasium": package_version("gymnasium"),
        "rware": package_version("rware"),
        "pyyaml": package_version("PyYAML"),
        "scipy": package_version("scipy"),
        "pandas": package_version("pandas"),
        "pid": os.getpid(),
        "config": cfg,
    }


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, default=str)
