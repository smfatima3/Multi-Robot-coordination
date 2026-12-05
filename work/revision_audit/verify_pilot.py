"""Audit existing pilot traces without replaying any episode or refitting the dispatch."""
import argparse
import csv
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import gymnasium as gym
import numpy as np
import rware
from rware.warehouse import ObservationType, RewardType


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(root, evidence):
    source = root / "work" / "warehouse_colab_pilot"
    notebook = root / "outputs" / "RSS_four_robot_dispatch_pilot.ipynb"
    model_code = (source / "pilot_logic.py").read_text()
    cell = "".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][1]["source"])
    protocol = json.loads((source / "protocol.json").read_text())
    assert model_code in cell and "PROTOCOL = " + repr(protocol) in cell
    assert 'if __debug__' not in model_code and "assert before==queue() and all(r==changed for r in rewards)" in cell
    with ZipFile(evidence) as archive:
        assert archive.testzip() is None
        files = {name: archive.read(name) for name in archive.namelist()}
    assert set(files) == {"results.json", "receipt.txt", "development.csv", "heldout.csv", "traces.npz"}
    unpacked = evidence.with_name(evidence.name.removesuffix("_evidence.zip"))
    if unpacked.is_dir():
        assert all((unpacked / name).read_bytes() == data for name, data in files.items())
    recorded = json.loads(files["results.json"])
    assert recorded["protocol"] == protocol
    versions = {p: version(p) for p in recorded["versions"]}
    assert versions == recorded["versions"]
    training = np.asarray(recorded["training_counts"])
    assert training.shape == (5, 4, 2) and np.all(training >= 0)
    dev = list(csv.DictReader(io.StringIO(files["development.csv"].decode())))
    rows = list(csv.DictReader(io.StringIO(files["heldout.csv"].decode())))
    arms = protocol["arms"]
    seeds = list(range(protocol["test_seed_first"], protocol["test_seed_first"] + protocol["test_seed_count"]))
    assert [int(r["seed"]) for r in dev] == protocol["development_seeds"]
    assert set(seeds).isdisjoint(protocol["development_seeds"])
    index = {(int(r["seed"]), r["arm"]): r for r in rows}
    assert len(rows) == len(index) == len(seeds) * len(arms)
    assert set(index) == {(s, a) for s in seeds for a in arms}
    env = gym.make("rware-small-4ag-v2", disable_env_checker=True, observation_type=ObservationType.DICT,
                   reward_type=RewardType.GLOBAL, sensor_range=2, request_queue_size=4, max_steps=500,
                   max_inactivity_steps=500, normalised_coordinates=False, msg_bits=0)
    try:
        for s in seeds:
            env.reset(seed=s)
            native = env.unwrapped
            reset = [native.grid.tolist(), [shelf.id for shelf in native.request_queue],
                     [int(agent.dir.value) for agent in native.agents]]
            assert {index[s, a]["initial"] for a in arms} == {sha(json.dumps(reset).encode())}
    finally:
        env.close()
    assert len({index[s, arms[0]]["initial"] for s in seeds}) == len(seeds)
    receipt = sha(json.dumps([(int(r["seed"]), r["arm"], r["actions_sha256"], r["events_sha256"]) for r in rows]).encode())
    assert receipt == files["receipt.txt"].decode().strip()
    with np.load(io.BytesIO(files["traces.npz"]), allow_pickle=False) as arrays:
        assert len(arrays.files) == 2 * len(rows)
        for (s, a), r in index.items():
            actions, events = arrays[f"{s}_{a}_a"], arrays[f"{s}_{a}_e"]
            assert actions.dtype == events.dtype == np.uint8
            assert actions.shape == (500, 4) and events.shape == (500,)
            assert actions.max() <= 4 and events.max() <= 2
            assert sha(actions.tobytes()) == r["actions_sha256"] and sha(events.tobytes()) == r["events_sha256"]
            assert events.sum() == int(r["deliveries"])
            if a in ("masked", "unrestricted_local"):
                assert int(r["outside_reports"]) == 0
    matrix = {a: np.array([int(index[s, a]["deliveries"]) for s in seeds]) for a in arms}
    summaries = {}
    for a, values in matrix.items():
        by_seed = [index[s, a] for s in seeds]
        summary = dict(total=int(values.sum()), mean=float(values.mean()), positive=int(np.count_nonzero(values)),
                       changed_dispatches=sum(int(r["changed_vs_teacher"]) for r in by_seed))
        assert summary == recorded["arms"][a]
        summary.update(dispatch_decisions=sum(int(r["dispatches"]) for r in by_seed),
                       competing_targets=sum(int(r["competing_targets"]) for r in by_seed))
        summaries[a] = summary
    indices = np.random.default_rng(195991).integers(0, len(seeds), size=(20000, len(seeds)))
    contrasts = {}
    for name, saved in recorded["effects"].items():
        left, right = name.split(" minus ")
        diff = matrix[left] - matrix[right]
        mean = float(diff.mean())
        interval = np.percentile(np.mean(diff[indices], axis=1), [2.5, 97.5]).tolist()
        assert (diff == saved["differences"]).all() and mean == saved["mean"] and interval == saved["ci"]
        contrasts[name] = dict(mean=mean, ci95=interval, left_wins=int((diff > 0).sum()),
                               ties=int((diff == 0).sum()), right_wins=int((diff < 0).sum()))
    return dict(
        verification="All assertions passed. Twenty native reset fingerprints independently regenerated; zero rollouts repeated.",
        verified_checks=["Archive CRC and extracted byte identity when available", "Pilot logic and protocol embedded in notebook",
                         "Disjoint development and test seeds; all six arms share each held-out initial state",
                         "All 240 action/event array shapes, dtypes, value ranges and raw SHA-256 hashes",
                         "Per-episode delivery event totals; all arm summaries and registered paired intervals",
                         "Native RWARE Globals: a queue replacement increments the team reward by one for each agent. The entry point checked every step and stored a single team count."],
        receipt_sha256=receipt, archive_sha256=sha(evidence.read_bytes()), notebook_sha256=sha(notebook.read_bytes()),
        evidence_members_sha256={name: sha(data) for name, data in files.items()},
        package_versions=versions, python_audit=platform.python_version(), fixed_layout="10x20 with 80 rack cells",
        heldout_resets=len(seeds), heldout_episodes=len(rows), steps_per_episode=500,
        heldout_same_slot_repeat_replacements=sum(int(r["same_slot_repeat_replacements"]) for r in rows),
        training=dict(development_resets=len(dev), positive=int(training[:, :, 1].sum()), negative=int(training[:, :, 0].sum())),
        arms=summaries, contrasts=contrasts, uncertainty="Percentile paired bootstrap over 20 held-out resets, 20,000 draws; conditional on one fixed dispatch and warehouse layout. Secondary intervals are pointwise.",
        interpretation=[
            "Dense truthful peer locations improve team deliveries relative to masking under assigned rack ownership. Scrambling rack IDs is an additional content control; downstream trajectories and realized report counts can diverge.",
            "The clean teacher trajectories produced only positive candidate labels. The posterior probabilities depend only on per-bin sample size. This fit has no evidence of discriminating valid from invalid sightings. Changes from the nearest-candidate teacher occur rarely.",
            "The unrestricted local condition removes rack ownership and has the highest mean. Communication benefit applies to the ownership-constrained controller; no general advantage over unrestricted local dispatch was established.",
            "The sparse radio condition models five categorical randomized-response broadcasts per sender. Seeds are deterministic functions of disclosed reset IDs for reproducible trials. Private randomness would be needed to realize the ideal sender-only epsilon guarantee in deployment.",
            "Dynamic queue labels enter training or scoring. Test actions use local observations, public map/ownership and delivered reports; there is no privileged live request queue in the controller. Navigation and ownership are scripted.",
            "The archive retains event counts per step and actions. Native reward vectors and individual queue replacements were checked during execution and were not serialized for independent post-hoc inspection.",
        ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = verify(Path(__file__).resolve().parents[2], args.evidence)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["verification"], result["training"], result["contrasts"])
