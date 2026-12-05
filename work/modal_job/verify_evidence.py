"""Independently check the full-budget Modal archive and reproduce its primary contrast."""
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats
import yaml


INPUTS = Path(__file__).resolve().parent / "inputs"
SPEC = json.loads((INPUTS / "protocol.json").read_text())
SEEDS = SPEC["full"]["training_seeds"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(archive):
    def load(path):
        return json.loads(archive.read(path))

    def fingerprint(stage, seed):
        prefix = f"{stage}/full/{seed}/train/"
        status = load(prefix + "status.json")
        assert status["state"] == "completed" and status["seed"] == seed
        updates = [json.loads(row) for row in archive.read(prefix + "updates.jsonl").splitlines()]
        assert [row["global_environment_steps"] for row in updates] == list(range(4096, 2002945, 4096))
        assert all(row["updates_total"] == 489 and math.isfinite(row["loss_mean"]) for row in updates)
        return digest(archive.read(prefix + "checkpoint.pt")), digest(archive.read(prefix + "config.yaml"))

    def trace(prefix, report, arm, seed, expected_hash):
        data = archive.read(f"{prefix}/{arm}.npz")
        assert digest(data) == report["trace_sha256"]
        rows = report["episodes"]
        with np.load(io.BytesIO(data), allow_pickle=False) as tr:
            ids = np.arange(10000000 + seed * 1000, 10000000 + seed * 1000 + 32)
            actions = tr["action"]
            deliveries = tr["deliveries"].sum(axis=0)
            assert np.array_equal(tr["episode_ids"], ids) and actions.shape == (500,32,4)
            assert np.all(actions < 5) and tr["deliveries"].shape == (500,32)
            if arm != "random":
                assert np.array_equal(actions, tr["action_" + arm.split("_")[1]])
                edges = tr["live_graph"].sum(axis=(0,2))
                changes = (tr["action_live"] != tr["action_masked"]).sum(axis=(0,2))
                assert edges.tolist() == [r["edges"] for r in rows]
                assert changes.tolist() == [r["same_state_action_changes"] for r in rows]
            for i, row in enumerate(rows):
                assert row["training_seed"] == seed and row["episode_seed"] == ids[i] and row["steps"] == 500
                assert row["deliveries"] == deliveries[i] and row["throughput"] == deliveries[i]/500
                assert row["checkpoint_sha256"] == expected_hash
                assert row["arm"] == arm and digest(actions[:,i].tobytes()) == row["action_sha256"]
            assert len(rows) == 32
        return rows

    status = load("progress.json")["state"]
    assert status.startswith("E1") and "complete" in status
    result = load("e1/full/summary.json")
    arms = {row["arm"]:row for row in result["arms"]}
    assert set(arms) == set(SPEC["arms"])
    assert sum(x["deliveries"] for x in load("event_counter.json")["observed_steps"]) == 1
    assert len({load(f"workers/clean-{s}.json")["gpu_uuid"] for s in (6201,6205)}) == 2
    independent = {}
    for seed in SEEDS:
        folder = f"e1/full/{seed}"
        ckpt, config = fingerprint("e1", seed)
        identity = load(f"{folder}/checkpoint_identity.json")
        receipt = load(f"{folder}/evaluation/verified.json")
        assert identity == receipt["checkpoint"] and identity["checkpoint_sha256"] == ckpt
        assert identity["seed"] == seed and identity["profile"] == "full" and identity["config_sha256"] == config
        assert identity["v8_archive_sha256"] == SPEC["v8_archive_sha256"]
        for key, file in (("protocol_sha256","protocol.json"),("train_script_sha256","train_clean.py"),("common_sha256","common.py")):
            assert identity[key] == digest((INPUTS / file).read_bytes())
        assert receipt["eval_script_sha256"] == digest((INPUTS/"evaluate_peers.py").read_bytes())
        assert receipt["train_steps"] == 2002944 and receipt["evaluation_device"] == "cpu"
        independent[seed] = {}
        for arm in SPEC["arms"]:
            ev = f"{folder}/evaluation"
            rows = trace(ev, load(f"{ev}/{arm}.json"), arm, seed, None if arm == "random" else ckpt)
            independent[seed][arm] = rows
        for matched in zip(*independent[seed].values(), strict=True):
            assert len({row["initial_state_sha256"] for row in matched}) == 1
        private = [independent[seed][f"private_{end}"] for end in ("live","masked","shuffled")]
        for live, masked, shuffled in zip(*private, strict=True):
            if live["edges"] == 0:
                assert live["action_sha256"] == masked["action_sha256"] == shuffled["action_sha256"]
    for arm, row in arms.items():
        episodes = [r for seed in SEEDS for r in independent[seed][arm]]
        counts = Counter()
        for episode in episodes:
            for k in ("deliveries","steps","edges","same_state_action_changes","nonzero_aggregates","blocked_forward"):
                counts[k] += episode.get(k,0)
        assert all(row[k] == counts[k] for k in counts if k in row)
        assert row["episodes"] == len(episodes) == 256
        assert row["positive_episodes"] == sum(r["deliveries"] > 0 for r in episodes)
        assert row["throughput"] == counts["deliveries"] / counts["steps"]
    for contrast in result["effects"]:
        left, right = contrast["live"], contrast["reference"]
        differences = [np.mean([a["throughput"] - b["throughput"] for a,b in
                                 zip(independent[s][left], independent[s][right], strict=True)]) for s in SEEDS]
        np.testing.assert_allclose(differences, contrast["seed_differences"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.mean(differences), contrast["mean_difference"])
        if stats.sem(differences) > 0:
            interval = stats.t.interval(.95, 7, loc=np.mean(differences), scale=stats.sem(differences))
            np.testing.assert_allclose(interval, [contrast["ci_low"], contrast["ci_high"]], atol=1e-14)
        else:
            assert contrast["ci_low"] is None and contrast["ci_high"] is None
    has_private_edge = any(row.get("edges",0) for arm,row in arms.items() if arm.startswith("private_"))
    e2_required = not has_private_edge and arms["clean_live"]["deliveries"] > arms["random"]["deliveries"]
    assert e2_required == (status == "E1 and E2 complete")
    if e2_required:
        d = []
        for seed in SEEDS:
            folder = f"e2/full/{seed}"
            ckpt, config = fingerprint("e2", seed)
            receipt = load(f"{folder}/verified.json")
            assert receipt["training_forwards_with_zero_peer"] > 0 and receipt["realized_train_steps"] == 2002944
            assert receipt["paired_episodes"] == 32 and receipt["actual_training_config_sha256"] == config
            assert receipt["runner_sha256"] == digest((INPUTS / "no_peer_control.py").read_bytes())
            assert receipt["checkpoint_sha256"] == ckpt and receipt["training_seed"] == seed
            assert receipt["reference_checkpoint_sha256"] == independent[seed]["clean_live"][0]["checkpoint_sha256"]
            cfg1 = yaml.safe_load(archive.read(f"e1/full/{seed}/train/config.yaml"))
            cfg2 = yaml.safe_load(archive.read(f"{folder}/train/config.yaml"))
            cfg1["method"]["peer_aggregate"] = "zero_at_training_and_inference"
            assert cfg1 == cfg2
            ev = f"{folder}/evaluation"
            rows = trace(ev, load(f"{ev}/no_peer.json"), "clean_masked", seed, ckpt)
            pairs = list(csv.DictReader(io.StringIO(archive.read(f"{ev}/paired.csv").decode())))
            deltas = []
            for a,b,p in zip(independent[seed]["clean_live"],rows,pairs,strict=True):
                assert a["initial_state_sha256"] == b["initial_state_sha256"]
                delta = a["deliveries"] - b["deliveries"]
                assert int(p["episode_seed"]) == b["episode_seed"] and int(p["live_minus_no_peer"]) == delta
                deltas.append(delta / 500)
            d.append(float(np.mean(deltas)))
        np.testing.assert_allclose(load("e2/effects.json")["mean_paired_differences_per_step"],d)
    return dict(state=status, training_seeds=SEEDS, E1_episodes=1792, E2_episodes=256 if e2_required else 0,
                training_steps_per_seed=2002944, arms=result["arms"], effects=result["effects"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    with zipfile.ZipFile(sys.argv[1]) as z:
        findings = verify(z)
    print(json.dumps(findings, indent=2))
