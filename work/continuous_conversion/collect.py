"""Replay each previously recorded correction, withholding one receiver's reports once."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from replay import TRANSFER, SLOTS, replay
sys.path.insert(0, str(TRANSFER))
from run import check_lock


HERE = Path(__file__).resolve().parent
SPEC = json.loads((TRANSFER / "protocol.json").read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trajectory(folder, label, arrays):
    path = folder / (label + ".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return digest(path)


def time_of_order(trace, t, shelf):
    queue = trace["initial_queue"].tolist()
    for step, slot, old, new in trace["replacements"]:
        if step >= t:
            break
        queue[slot] = new
    assert shelf in queue
    slot = queue.index(shelf)
    for step, changed_slot, old, _ in trace["replacements"]:
        if step >= t and changed_slot == slot:
            assert old == shelf
            return int(step)
    return -1


def collect(task):
    layout, seed, split, key = task
    folder = HERE / "runs" / split / layout
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / f"{seed}.json"
    path = TRANSFER / "runs" / split / layout / f"{seed}-private_need.npz"
    folder_traces = folder / str(seed)
    folder_traces.mkdir(exist_ok=True)
    if receipt.exists():
        data = json.loads(receipt.read_bytes())
        assert data["key"] == key and data["original_sha256"] == digest(path)
        for label, fingerprint in data["traces"].items():
            assert digest(folder_traces / (label + ".npz")) == fingerprint
        return len(data["rows"])
    factual = replay(layout, seed, expected=path)
    traces = {"factual": trajectory(folder_traces, "factual", factual)}
    rows = []
    qualifying = (factual["requested_ids"] >= 0) & (factual["shadow_requested_ids"] < 0)
    for k, robot in np.argwhere(qualifying).tolist():
        t = SLOTS[k]
        omitted = replay(layout, seed, t, robot)
        assert np.array_equal(factual["actions"][:t], omitted["actions"][:t])
        assert np.array_equal(factual["events"][:t], omitted["events"][:t])
        for array in ("replacements", "pickups"):
            fa, om = factual[array], omitted[array]
            assert np.array_equal(fa[fa[:, 0] < t], om[om[:, 0] < t])
        for dest, masked in (("selected", "shadow_selected"), ("requested_ids", "shadow_requested_ids")):
            assert omitted[dest][k, robot] == factual[masked][k, robot]
        assert omitted["actions"][t, robot] == factual["shadow_actions"][k, robot]
        others = [i for i in range(4) if i != robot]
        assert np.array_equal(factual["actions"][t, others], omitted["actions"][t, others])
        assert np.array_equal(factual["selected"][k, others], omitted["selected"][k, others])
        shelf = int(factual["requested_ids"][k, robot])
        row = dict(t=t, robot=robot, shelf_id=shelf, distance=int(factual["target_dist"][k, robot]))
        for label, trace in (("factual", factual), ("omitted", omitted)):
            completed = time_of_order(trace, t, shelf)
            pickups = [int(step) for step, _, sid in trace["pickups"] if step >= t and sid == shelf]
            assert completed < 0 or (pickups and pickups[0] <= completed)
            row.update({label + "_target_time": completed, label + "_target_100": int(t <= completed < t+100),
                        label + "_target_500": int(completed >= 0), label + "_total": int(trace["events"].sum()),
                        label + "_window": int(trace["events"][t:t+100].sum()),
                        label + "_pickup_time": pickups[0] if pickups else -1})
        tag = f"omit-{t}-{robot}"
        traces[tag] = trajectory(folder_traces, tag, omitted)
        rows.append(row)
    packed = dict(layout=layout, seed=seed, key=key, original_sha256=digest(path), traces=traces, rows=rows)
    tmp = receipt.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(packed, indent=2), encoding="utf-8")
    tmp.replace(receipt)
    return len(rows)


def main():
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("smoke", "heldout"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = {"parent_lock": check_lock(), "files": {name: digest(HERE / name) for name in
                                                       ("collect.py", "protocol.json", "replay.py")}}
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    lock = HERE / "lock.json"
    if lock.exists():
        assert json.loads(lock.read_bytes())["key"] == key
    else:
        assert not (HERE / "runs").exists()
        lock.write_text(json.dumps(dict(key=key, manifest=manifest, utc=datetime.now(timezone.utc).isoformat()),
                                   indent=2), encoding="utf-8")
    tasks = [(name, SPEC["smoke_seeds"][name] if args.split == "smoke" else v["first_seed"] + i,
              args.split, key) for i in range(1 if args.split == "smoke" else SPEC["seeds_per_layout"])
             for name, v in SPEC["layouts"].items()]
    count = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, n in enumerate(pool.map(collect, tasks), 1):
            count += n
            if i % 32 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} verified starts, {count} single-receiver omissions", flush=True)
    if args.split == "heldout":
        assert count == 182


if __name__ == "__main__":
    main()
