"""Independent checks of paired warehouse traces, with optional fresh simulator replay."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "protocol.json").read_bytes())
SLOTS = np.array(SPEC["clock"])
AMBIENT = ("class", "local_count", "local_true", "clean_opportunity",
           "clean_available_true", "clean_code", "private_code", "catalog_size")


def unpack(path):
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files if k != "row"}
        out["row"] = json.loads(data["row"].item())
    return out


def audit_episode(data, layout, seed, arm, key):
    row = data["row"]
    assert (row["layout_name"], row["seed"], row["arm"], row["source_key"]) == (layout, seed, arm, key)
    for name, a in data.items():
        if name not in ("row", "signal_keys"):
            assert sha256(a.tobytes()).hexdigest() == row[name + "_sha256"]
    events, rewards, changes = (data[k] for k in ("events", "rewards", "replacements"))
    assert events.shape == (500,) and rewards.shape == (500, 4)
    assert data["actions"].shape == (500, 4) and (data["actions"] <= 4).all()
    assert (events[:, None] == rewards).all()
    assert changes.shape == (row["deliveries"], 4)
    assert np.array_equal(np.bincount(changes[:, 0], minlength=500), events)
    assert np.all(np.diff(changes[:, 0]) >= 0)
    queue = data["initial_queue"].tolist()
    assert len(queue) == len(set(queue)) == 4
    for t, slot, old, new in changes:
        assert 0 <= t < 500 and 0 <= slot < 4 and queue[slot] == old and new not in queue
        queue[slot] = new
    assert queue == data["final_queue"].tolist()
    sig = {str(name): data["signal"][:, :, i] for i, name in enumerate(data["signal_keys"])}
    assert data["signal"].shape[:2] == (len(SLOTS), 4)
    assert np.array_equal(data["actions"][SLOTS], sig["actual_action"])
    assert np.array_equal(sig["action_changed"], sig["actual_action"] != sig["shadow_action"])
    assert np.array_equal(sig["target_changed"], sig["actual_target"] != sig["shadow_target"])
    for numerator, denom in (("local_true", "local_count"), ("received_true", "received"),
                             ("clean_available_true", "clean_opportunity")):
        assert ((0 <= sig[numerator]) & (sig[numerator] <= sig[denom])).all()
    assert ((sig["class"] >= 0) & (sig["class"] <= 2)).all()
    assert (sig["local_count"][sig["class"] == 1] > 0).all()
    assert (sig["local_count"][sig["class"] == 2] == 0).all()
    for name in ("clean_code", "private_code", "actual_target", "shadow_target"):
        assert ((-1 <= sig[name]) & (sig[name] < 80)).all()
    assert ((sig["catalog_size"] >= 1) & (sig["catalog_size"] <= 26)).all()
    assert (sig["clean_code"][sig["catalog_size"] == 1] == -1).all()
    assert (sig["private_code"][sig["catalog_size"] == 1] == -1).all()
    for name in ("clean_code", "private_code"):
        code = sig[name]
        assert ((code < 0) | (code % 4 != np.arange(4))).all()
    for name in ("actual_target", "shadow_target"):
        targets = sig[name]
        assert ((targets < 0) | (targets % 4 == np.arange(4))).all()
    same = sig["received"] == 0
    assert not (sig["action_changed"][same].any() or sig["target_changed"][same].any())
    gate = {"known": {1}, "need": {2}, "all": {1, 2}, "masked": set()}[arm.split("_")[-1]]
    routed = []
    for k in range(len(SLOTS)):
        private = arm.startswith("private_")
        chosen = sig["private_code" if private else "clean_code"][k].tolist()
        clean = sig["clean_code"][k].tolist()
        admitted = []
        for i in range(4):
            clean_set = {c for c in clean if c >= 0 and c % 4 == i}
            report_set = {c for c in chosen if c >= 0 and c % 4 == i and sig["class"][k, i] in gate}
            assert sig["clean_opportunity"][k, i] == len(clean_set)
            assert sig["received"][k, i] == len(report_set)
            admitted.append(frozenset(report_set))
        routed.append(admitted)
    return sig, routed


def check_pair(lhs, rhs, left, right, counts):
    assert lhs["row"]["initial"] == rhs["row"]["initial"]
    assert lhs["row"]["layout_sha"] == rhs["row"]["layout_sha"]
    assert lhs["row"]["radio_seed"] == rhs["row"]["radio_seed"]
    assert np.array_equal(lhs["initial_queue"], rhs["initial_queue"])
    different = np.flatnonzero(np.any(lhs["actions"] != rhs["actions"], axis=1))
    cutoff = int(different[0]) if len(different) else 500
    counts["paired pre-divergence action steps"] += cutoff
    assert np.array_equal(lhs["events"][:cutoff], rhs["events"][:cutoff])
    la, ra = lhs["replacements"], rhs["replacements"]
    assert np.array_equal(la[la[:, 0] < cutoff], ra[ra[:, 0] < cutoff])
    lsig, ladmitted = left
    rsig, radmitted = right
    same_admission_history = [True] * 4
    for k, t in enumerate(SLOTS):
        if t > cutoff:
            break
        for key in AMBIENT:
            assert np.array_equal(lsig[key][k], rsig[key][k]), (key, k)
        for i in range(4):
            if same_admission_history[i]:
                # Same full physical past and same past report history leaves identical local controller state.
                for key in ("shadow_target", "shadow_action"):
                    assert lsig[key][k, i] == rsig[key][k, i]
            same_admission_history[i] &= ladmitted[k][i] == radmitted[k][i]
            if same_admission_history[i]:
                for key in ("actual_target", "actual_action"):
                    assert lsig[key][k, i] == rsig[key][k, i]
        counts["paired pre-decision radio slots"] += 1
    if cutoff < 500:
        assert not all(same_admission_history), "actions diverged before content admission could differ"
    counts["arm pairs"] += 1


def replay_one(split, layout, seed, key, temp):
    from episode import episode
    geometry = (HERE / "side_layout.txt").read_text("ascii").strip() if layout == "side" else None
    for arm in SPEC["arms"]:
        path = Path(temp) / layout / f"{seed}-{arm}.npz"
        episode(layout, seed, arm, geometry, key, path)
        old = unpack(HERE / "runs" / split / layout / path.name)
        new = unpack(path)
        assert old.keys() == new.keys() and old["row"] == new["row"]
        for k in new.keys() - {"row"}:
            assert new[k].dtype == old[k].dtype and np.array_equal(new[k], old[k]), (layout, seed, arm, k)


def check_original_notebook(split, seed):
    from episode import previous
    ns, _, counts = previous.frozen_components()
    dispatch = ns["Dispatch"](False)
    dispatch.counts[:] = counts
    row, actions, events = ns["run_episode"](seed, "masked", dispatch)
    saved = unpack(HERE / "runs" / split / "original" / f"{seed}-masked.npz")
    assert row["deliveries"] == saved["row"]["deliveries"]
    assert np.array_equal(actions, saved["actions"]) and np.array_equal(events, saved["events"])


def main():
    if not __debug__:
        raise RuntimeError("Optimized Python disables the evidence checks")
    from run import check_lock
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("smoke", "heldout"), required=True)
    p.add_argument("--replay", action="store_true", help="Rerun the first complete paired start of each layout")
    args = p.parse_args()
    key = check_lock()
    counts = Counter()
    splitdir = HERE / "runs" / args.split
    unique_initials = set()
    all_maps = set()
    expected_files = set()
    ledger = sha256()
    for layout, settings in SPEC["layouts"].items():
        seeds = ([SPEC["smoke_seeds"][layout]] if args.split == "smoke" else
                 range(settings["first_seed"], settings["first_seed"] + SPEC["seeds_per_layout"]))
        layout_digest = None
        for seed in seeds:
            dataset, audits = {}, {}
            for arm in SPEC["arms"]:
                path = splitdir / layout / f"{seed}-{arm}.npz"
                expected_files.add(path)
                data = unpack(path)
                dataset[arm] = data
                audits[arm] = audit_episode(data, layout, seed, arm, key)
                ledger.update(json.dumps(data["row"], sort_keys=True).encode() + b"\n")
                counts["episodes"] += 1
                counts["native steps"] += len(data["events"])
                counts["replayed native order replacements"] += len(data["replacements"])
                counts["sender packets and receiver gates checked"] += len(SLOTS) * 4
                if layout_digest is None:
                    layout_digest = data["row"]["layout_sha"]
                assert data["row"]["layout_sha"] == layout_digest
            for a, b in combinations(SPEC["arms"], 2):
                check_pair(dataset[a], dataset[b], audits[a], audits[b], counts)
            initial = dataset["masked"]["row"]["initial"]
            assert initial not in unique_initials
            unique_initials.add(initial)
            counts["matched starts"] += 1
        all_maps.add(layout_digest)
        if args.replay:
            with TemporaryDirectory(prefix="rware-trace-audit-") as temp:
                replay_one(args.split, layout, seeds[0], key, temp)
            counts["bit-identical fresh episode replays"] += len(SPEC["arms"])
            if layout == "original":
                check_original_notebook(args.split, seeds[0])
                counts["original notebook masked actions and events matched"] += 1
    assert len(all_maps) == len(SPEC["layouts"])
    assert set(splitdir.rglob("*.npz")) == expected_files
    print("Warehouse trace audit passed for", args.split)
    print("Frozen source and runtime key", key)
    print("Ordered episode ledger SHA256", ledger.hexdigest())
    for label, count in counts.items():
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()
