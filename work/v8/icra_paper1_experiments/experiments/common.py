from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from icra_privacy.config import apply_overrides, load_config  # noqa: E402
from icra_privacy.io import ensure_dir, write_json, write_yaml  # noqa: E402


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_experiment_config(configs: Iterable[str | Path], overrides: list[str] | None = None) -> dict[str, Any]:
    paths = [repo_path(path) for path in configs]
    return apply_overrides(load_config(paths), overrides)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="YAML config path. May be supplied multiple times and is merged in order.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        help="Dotted KEY=VALUE override. May be repeated.",
    )


def default_base_configs(extra: list[str] | None = None) -> list[str]:
    return ["configs/base.yaml", *(extra or [])]


def seed_dir(root: Path, seed: int) -> Path:
    return root / f"seed_{int(seed):03d}"


def checkpoint_for(root: Path, seed: int) -> Path:
    return seed_dir(root, seed) / "checkpoint.pt"


def parse_seeds(text: str | None, fallback: Iterable[int]) -> list[int]:
    if not text:
        return [int(x) for x in fallback]
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def simplex_allocations(step: float, minimum: float) -> list[dict[str, float]]:
    if not 0.0 < step <= 1.0:
        raise ValueError("simplex step must lie in (0,1]")
    if not 0.0 < minimum < 1.0 / 3.0 + 1e-12:
        raise ValueError("minimum fraction must lie in (0, 1/3]")
    units = round(1.0 / step)
    if abs(units * step - 1.0) > 1e-8:
        raise ValueError("simplex step must divide 1 exactly")
    min_units = int(round(minimum / step))
    if abs(min_units * step - minimum) > 1e-8:
        raise ValueError("minimum fraction must be a multiple of simplex step")
    rows: list[dict[str, float]] = []
    for g in range(min_units, units + 1):
        for z in range(min_units, units - g + 1):
            i = units - g - z
            if i < min_units:
                continue
            vals = [g * step, z * step, i * step]
            if abs(sum(vals) - 1.0) > 1e-8:
                continue
            rows.append({"global": vals[0], "zone": vals[1], "individual": vals[2]})

    # The confirmatory reference must be evaluated exactly, even when the
    # plotting grid cannot represent 1/3 with the requested step size.
    uniform = {"global": 1.0 / 3.0, "zone": 1.0 / 3.0, "individual": 1.0 / 3.0}
    if not any(all(abs(row[k] - uniform[k]) < 1e-10 for k in uniform) for row in rows):
        rows.append(uniform)
    return rows


def allocation_slug(allocation: dict[str, float]) -> str:
    return "g{:.3f}_z{:.3f}_i{:.3f}".format(
        float(allocation["global"]),
        float(allocation["zone"]),
        float(allocation["individual"]),
    ).replace(".", "p")


def dump_run_index(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def completed_checkpoint(path: Path, cfg: dict) -> bool:
    if not path.exists():
        return False
    from icra_privacy.config import load_yaml
    from icra_privacy.repro import source_hash
    status_path = path.parent / "status.json"
    manifest_path = path.parent / "manifest.json"
    if not status_path.exists() or json.loads(status_path.read_text()).get("state") != "completed":
        raise RuntimeError(f"Incomplete checkpoint: {path}. Preserve this run and choose a new output directory.")
    if not manifest_path.exists() or json.loads(manifest_path.read_text()).get("source_sha256") != source_hash():
        raise RuntimeError(f"Checkpoint source version is not the audited current version: {path}")
    if load_yaml(path.parent / "config.yaml") != cfg:
        raise RuntimeError(f"Checkpoint configuration mismatch: {path}")
    return True


def require_go(relative_path: str) -> None:
    path = repo_path(relative_path)
    if not path.exists() or json.loads(path.read_text()).get("passed") is not True:
        raise RuntimeError(f"Required scientific GO gate missing or failed: {path}")


def save_generated_method(path: Path, name: str, allocation: dict[str, float]) -> None:
    write_yaml(
        path,
        {
            "method": {"name": name},
            "privacy": {
                "enabled": True,
                "allocation_mode": "derived" if name == "derived" else "static",
                "allocation_fractions": {key: float(value) for key, value in allocation.items()},
            },
        },
    )
