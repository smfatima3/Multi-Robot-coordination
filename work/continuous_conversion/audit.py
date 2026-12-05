"""Independently check selective omission receipts using saved trajectories only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "continuous_transfer"
SOURCE = json.loads((PARENT / "protocol.json").read_bytes())
CLOCK = SOURCE["clock"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def same(a, b):
    np.testing.assert_array_equal(a, b)


def audit_trace(trace):
    actions, events, changes, pickups = [trace[n] for n in ("actions", "events", "replacements", "pickups")]
    assert actions.shape == (500, 4) and events.shape == (500,)
    assert np.isin(actions, np.arange(5)).all()
    assert changes.shape[1:] == (4,) and pickups.shape[1:] == (3,)
    same(events, np.bincount(changes[:, 0], minlength=500))
    assert np.all(np.diff(changes[:, 0]) >= 0) and np.all(np.diff(pickups[:, 0]) >= 0)
    assert np.all((pickups[:, 0] >= 0) & (pickups[:, 0] < 500))
    assert np.all((pickups[:, 1] >= 0) & (pickups[:, 1] < 4))
    assert np.all((pickups[:, 2] >= 1) & (pickups[:, 2] <= 80))
    assert np.all(actions[pickups[:, 0], pickups[:, 1]] == 4)
    assert len(set(map(tuple, pickups[:, :2]))) == len(pickups)
    queue = trace["initial_queue"].tolist()
    assert len(queue) == len(set(queue)) == 4
    for _, slot, old, new in changes:
        assert 0 <= slot < 4 and queue[slot] == old and new not in queue
        assert 1 <= old <= 80 and 1 <= new <= 80
        queue[slot] = int(new)
    same(queue, trace["final_queue"])
    for key in ("selected", "shadow_selected", "requested_ids", "shadow_requested_ids", "shadow_actions", "target_dist"):
        assert trace[key].shape == (5, 4)


def order_results(trace, t, shelf):
    changes = trace["replacements"]
    queue = trace["initial_queue"].copy()
    for _, slot, _, new in changes[changes[:, 0] < t]:
        queue[slot] = new
    assert np.count_nonzero(queue == shelf) == 1
    after = changes[changes[:, 0] >= t]
    matching = after[after[:, 2] == shelf]
    completed = int(matching[0, 0]) if len(matching) else -1
    if completed >= 0:
        assert matching[0, 1] == np.flatnonzero(queue == shelf)[0]
    pickups = trace["pickups"]
    local = pickups[(pickups[:, 0] >= t) & (pickups[:, 2] == shelf)]
    pickup = int(local[0, 0]) if len(local) else -1
    assert completed < 0 or t <= pickup <= completed
    return dict(target_time=completed, pickup_time=pickup, target_100=int(t <= completed < t+100),
                target_500=int(completed >= t), total=len(changes), window=int(np.count_nonzero(after[:, 0] < t+100)))


def audit_start(path, layout, seed, key, inventory, tally):
    rec = json.loads(path.read_bytes())
    assert (rec["layout"], rec["seed"], rec["key"]) == (layout, seed, key)
    original = PARENT / path.parent.parent.parent.name / path.parent.parent.name / layout / f"{seed}-private_need.npz"
    assert sha(original) == rec["original_sha256"]
    if inventory is not None:
        assert rec["original_sha256"] == inventory[original.relative_to(PARENT).as_posix()]
    old = read_npz(original)
    names = old["signal_keys"].tolist()
    sig = {k:old["signal"][:, :, j] for j,k in enumerate(names)}
    selected = {(CLOCK[k], i) for k,i in np.argwhere((sig["actual_target_true"] == 1) & (sig["shadow_target_true"] == 0))}
    assert len(rec["rows"]) == len(selected)
    assert {(r["t"],r["robot"]) for r in rec["rows"]} == selected
    trace_dir = path.with_suffix("")
    labels = {"factual"} | {f"omit-{t}-{i}" for t,i in selected}
    assert labels == set(rec["traces"]) == {p.stem for p in trace_dir.glob("*.npz")}
    def trace(label):
        file = trace_dir / (label+".npz")
        assert sha(file) == rec["traces"][label]
        value = read_npz(file)
        audit_trace(value)
        tally["trajectories"] += 1
        return value
    factual = trace("factual")
    for n in ("actions", "events", "replacements", "initial_queue", "final_queue"):
        same(factual[n], old[n])
    same(old["rewards"], np.broadcast_to(factual["events"][:, None], (500,4)))
    for field, source in (("selected","actual_target"), ("shadow_selected","shadow_target"), ("shadow_actions","shadow_action")):
        same(factual[field], sig[source])
    for field, source in (("requested_ids","actual_target_true"), ("shadow_requested_ids","shadow_target_true")):
        same(factual[field] > 0, sig[source])
    for row in rec["rows"]:
        t,i = row["t"], row["robot"]
        k = CLOCK.index(t)
        assert sig["class"][k,i] == 2 and sig["target_changed"][k,i] and sig["received"][k,i] > 0
        assert row["shelf_id"] == factual["requested_ids"][k,i] and factual["shadow_requested_ids"][k,i] == -1
        assert row["distance"] == factual["target_dist"][k,i] >= 0
        fork = trace(f"omit-{t}-{i}")
        same(fork["initial_queue"], factual["initial_queue"])
        for field in ("actions", "events"):
            same(fork[field][:t], factual[field][:t])
        for field in ("replacements", "pickups"):
            a, b = fork[field], factual[field]
            same(a[a[:,0] < t], b[b[:,0] < t])
        for field in ("selected", "requested_ids", "target_dist", "shadow_actions", "shadow_selected", "shadow_requested_ids"):
            same(fork[field][:k], factual[field][:k])
        for field in ("shadow_actions", "shadow_selected", "shadow_requested_ids"):
            same(fork[field][k], factual[field][k])
        others = np.arange(4) != i
        same(fork["actions"][t,others], factual["actions"][t,others])
        for n in ("selected","requested_ids","target_dist"):
            same(fork[n][k,others], factual[n][k,others])
        assert fork["selected"][k,i] == sig["shadow_target"][k,i]
        assert fork["actions"][t,i] == sig["shadow_action"][k,i] and fork["requested_ids"][k,i] == -1
        for label, branch in (("factual",factual), ("omitted",fork)):
            values = order_results(branch,t,row["shelf_id"])
            for n,value in values.items():
                assert value == row[f"{label}_{n}"], (path,t,i,n)
        for horizon, name in (("100","window"), ("500","total")):
            delta = row[f"factual_{name}"] - row[f"omitted_{name}"]
            focal = row[f"factual_target_{horizon}"] - row[f"omitted_target_{horizon}"]
            tally["team_delta_"+horizon] += delta
            tally["focal_delta_"+horizon] += focal
            tally["other_delta_"+horizon] += delta-focal
        tally["omissions"] += 1
    tally["starts"] += 1
    tally["starts_with_corrections"] += int(bool(selected))


def main():
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("heldout","smoke"), required=True)
    split = parser.parse_args().split
    lock = json.loads((HERE/"lock.json").read_bytes())
    key = hashlib.sha256(json.dumps(lock["manifest"],sort_keys=True).encode()).hexdigest()
    assert key == lock["key"]
    for n, h in lock["manifest"]["files"].items():
        assert sha(HERE/n) == h
    base = json.loads((PARENT/"lock.json").read_bytes())
    assert base["source_key"] == lock["manifest"]["parent_lock"]
    inventory = json.loads((PARENT/"analysis.json").read_bytes())["inventory_sha256"] if split=="heldout" else None
    tally = Counter()
    for layout, settings in SOURCE["layouts"].items():
        seeds = ([SOURCE["smoke_seeds"][layout]] if split=="smoke" else
                 range(settings["first_seed"],settings["first_seed"]+SOURCE["seeds_per_layout"]))
        folder = HERE/"runs"/split/layout
        assert {p.stem for p in folder.glob("*.json")} == {str(s) for s in seeds}
        for s in seeds:
            audit_start(folder/f"{s}.json", layout, s, key, inventory, tally)
    if split == "heldout":
        assert (tally["starts"], tally["omissions"], tally["starts_with_corrections"]) == (128,182,104)
    print(f"Independent native receipt audit passed ({split}).")
    print(json.dumps(tally, sort_keys=True))


if __name__ == "__main__":
    main()
