"""Freeze the design, then collect matched continuous RWARE shifts on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import rware.warehouse

from episode import episode


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE / "protocol.json").read_bytes())
LOCK = HERE / "lock.json"
FILES = [
    "work/continuous_transfer/" + n for n in
    ("protocol.json", "side_layout.txt", "run.py", "radio.py", "episode.py", "test_radio.py")
] + [
    "work/privacy_diagnosis/" + n for n in
    ("run.py", "shelf_radio.py", "protocol.json", "heldout_layout.txt")
] + [
    "work/warehouse_colab_pilot/ownership.py", "work/warehouse_colab_pilot/ownership_protocol.json",
    "outputs/RSS_four_robot_dispatch_pilot.ipynb", "outputs/RSS_four_robot_dispatch_pilot_evidence.zip"
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stable_manifest():
    return dict(
        sources={p: sha((ROOT / p).read_bytes()) for p in FILES},
        versions={p: version(p) for p in ("numpy", "rware", "gymnasium", "networkx", "PyYAML")},
        python=platform.python_version(),
        rware_warehouse_sha=sha(Path(rware.warehouse.__file__).read_bytes()),
    )


def check_lock(allow_create=False):
    manifest = stable_manifest()
    key = sha(json.dumps(manifest, sort_keys=True).encode())
    if LOCK.exists():
        saved = json.loads(LOCK.read_bytes())
        assert saved["source_key"] == key and saved["manifest"] == manifest, "Source or runtime differs from the lock"
    elif allow_create:
        assert not list((HERE / "runs").rglob("*.npz"))
        with LOCK.open("x", encoding="utf-8") as handle:
            json.dump(dict(source_key=key, manifest=manifest, utc=datetime.now(timezone.utc).isoformat()), handle, indent=2)
    else:
        raise RuntimeError("Freeze the protocol before collecting any trajectories")
    return key


def run_start(task):
    split, name, seed, key = task
    geometry = (HERE / "side_layout.txt").read_text("ascii").strip() if name == "side" else None
    dest = HERE / "runs" / split / name
    initials = set()
    layouts = set()
    for arm in SPEC["arms"]:
        path = dest / f"{seed}-{arm}.npz"
        episode(name, seed, arm, geometry, key, path)
        with np.load(path, allow_pickle=False) as saved:
            row = json.loads(saved["row"].item())
            initials.add(row["initial"])
            layouts.add(row["layout_sha"])
    assert len(initials) == len(layouts) == 1
    return name, seed


def main():
    if not __debug__:
        raise RuntimeError("Evidence checks require ordinary non-optimized Python")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("lock", "smoke", "heldout"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    key = check_lock(args.mode == "lock")
    print(f"Source lock {key}", flush=True)
    if args.mode == "lock":
        return
    if args.mode == "heldout":
        for name, seed in SPEC["smoke_seeds"].items():
            for arm in SPEC["arms"]:
                assert (HERE / "runs" / "smoke" / name / f"{seed}-{arm}.npz").exists()
    tasks = []
    for i in range(1 if args.mode == "smoke" else SPEC["seeds_per_layout"]):
        for name, settings in SPEC["layouts"].items():
            seed = SPEC["smoke_seeds"][name] if args.mode == "smoke" else settings["first_seed"] + i
            tasks.append((args.mode, name, seed, key))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(run_start, tasks), 1):
            if i % 16 == 0 or i == len(tasks):
                print(f"{args.mode} {i}/{len(tasks)} seven-arm starts verified", flush=True)


if __name__ == "__main__":
    main()
