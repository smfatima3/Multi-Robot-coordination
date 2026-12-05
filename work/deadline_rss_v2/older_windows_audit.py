"""Reconstruct elapsed-action endpoints from both archived, pre-deadline-study experiments."""
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / "outputs"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verified(archive, name, manifest):
    raw = archive.read(name)
    assert digest(raw) == manifest[name], name
    return raw


def single_order(path):
    counts, frame_counts, lengths = Counter(), Counter(), Counter()
    with ZipFile(path) as outer:
        manifest = json.loads(outer.read("manifest.json"))
        inner = verified(outer, "RSS_dispatch_heldout_evidence.zip", manifest)
    with ZipFile(BytesIO(inner)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        lock = json.loads(verified(archive, "lock.json", manifest))
        seeds = lock["seeds"]
        assert seeds == list(range(865000, 865768))
        for seed in seeds:
            case = json.loads(verified(archive, f"cases/{seed}.json", manifest))
            assert case["scenario"]["seed"] == seed
            assert [r["first"] for r in case["routes"]] == list(range(4))
            for route in case["routes"]:
                end, outgoing, incoming, rewards = route["queue_event"]
                assert route["event"] == 1 and outgoing != incoming and rewards == [1.] * 4
                assert len(route["actions"]) == end == route["steps"]
                lengths[end] += 1
            assert len({(f["condition"], f["channel"]) for f in case["frames"]}) == 12
            for frame in case["frames"]:
                route = case["routes"][frame["first"]]
                on_time = len(route["actions"]) <= 34
                assert on_time == frame["on_time"] and frame["steps"] == route["steps"]
                key = f"{frame['condition']}/{frame['channel']}"
                counts[key] += int(on_time)
                frame_counts[key] += 1
    assert set(frame_counts.values()) == {len(seeds)}
    return dict(starts=len(seeds), routes=sum(lengths.values()), frames=sum(frame_counts.values()),
                timely_per_condition_and_channel=counts, completions_on_action_34=lengths[34],
                heldout_archive_sha256=digest(inner),
                endpoint="A native queue change after at most 34 completed actions.")


def order_elapsed(trace, t, shelf):
    queue = trace["initial_queue"].tolist()
    changes = trace["replacements"]
    for index, slot, outgoing, incoming in changes:
        if index >= t:
            break
        assert queue[slot] == outgoing
        queue[slot] = incoming
    slot = queue.index(shelf)
    for index, changed, outgoing, _ in changes:
        if index >= t and changed == slot:
            assert outgoing == shelf
            return int(index) + 1 - t
    return None


def conversion(path):
    counts = Counter()
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("SHA256.json"))
        for layout, first_seed in (("original", 903100), ("side", 904100)):
            for seed in range(first_seed, first_seed + 64):
                stem = f"work/continuous_conversion/runs/heldout/{layout}/{seed}"
                receipt = json.loads(verified(archive, stem + ".json", manifest))
                assert (receipt["layout"], receipt["seed"]) == (layout, seed)
                counts["starts"] += 1
                counts["contributing_starts"] += bool(receipt["rows"])
                remaining = {k for k in receipt["traces"] if k != "factual"}
                factual = verified(archive, stem + "/factual.npz", manifest)
                assert digest(factual) == receipt["traces"]["factual"]
                for row in receipt["rows"]:
                    t, robot, shelf = row["t"], row["robot"], row["shelf_id"]
                    assert t in (0, 100, 200, 300, 400)
                    tag = f"omit-{t}-{robot}"
                    remaining.remove(tag)
                    omitted = verified(archive, stem + "/" + tag + ".npz", manifest)
                    assert digest(omitted) == receipt["traces"][tag]
                    counts["decisions"] += 1
                    for label, raw in (("factual", factual), ("omitted", omitted)):
                        with np.load(BytesIO(raw), allow_pickle=False) as trace:
                            elapsed = order_elapsed(trace, t, shelf)
                            assert len(trace["events"][t:t+100]) == 100
                            assert int(trace["events"][t:t+100].sum()) == row[label + "_window"]
                        timely = elapsed is not None and 1 <= elapsed <= 100
                        assert timely == row[label + "_target_100"]
                        counts[label + "_timely"] += int(timely)
                        counts[label + "_on_action_100"] += int(elapsed == 100)
                assert not remaining
    return dict(**counts, endpoint="First native replacement of the focal pending order in the 100 actions starting at the decision.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the verification assertions execute.")
    single = OUTPUTS / "RSS_prospective_dispatch_evidence.zip"
    continuous = OUTPUTS / "RSS_rack_choice_conversion_evidence.zip"
    result = dict(single_order=single_order(single), continuous_replay=conversion(continuous),
                  input_archives={f"outputs/{p.name}":digest(p.read_bytes()) for p in (single, continuous)},
                  audit_script_sha256=digest(Path(__file__).read_bytes()))
    (HERE / "older_windows_audit.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
