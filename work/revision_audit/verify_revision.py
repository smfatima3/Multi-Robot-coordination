"""Check saved receiver results and all new warehouse traces without training a policy."""
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
WORK = ROOT / "work"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify_ownership():
    folder = WORK / "warehouse_colab_pilot/ownership"
    report = load(folder / "results.json")
    spec = WORK / "warehouse_colab_pilot/ownership_protocol.json"
    assert load(spec) == report["protocol"]
    arms = report["protocol"]["arms"]
    alias = {"assigned_live":"dense_clean","assigned_masked":"masked","unrestricted_masked":"unrestricted_local"}
    with ZipFile(OUT / "RSS_four_robot_dispatch_pilot_evidence.zip") as archive:
        prior = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(io.StringIO(archive.read("heldout.csv").decode()))}
    verified = 0
    for group_name, group in report["groups"].items():
        check = []
        for seed in group["seeds"]:
            values, states = [], set()
            for arm in arms:
                if group_name == "pilot_addendum" and arm in alias:
                    row = prior[seed, alias[arm]]
                    values.append(int(row["deliveries"]))
                else:
                    with np.load(folder / f"{seed}-{arm}.npz", allow_pickle=False) as record:
                        row = json.loads(str(record["row"]))
                        assert row["design"] == sha(spec.read_bytes()) and row["seed"] == seed and row["arm"] == arm
                        actions, events = record["actions"], record["events"]
                        assert actions.shape == (500,4) and events.shape == (500,)
                        assert actions.max() < 5 and events.max() <= 2
                        assert actions.dtype == events.dtype == np.uint8
                        assert sha(actions.tobytes()) == row["actions_sha256"] and sha(events.tobytes()) == row["events_sha256"]
                        assert row["deliveries"] == int(events.sum())
                        if arm.endswith("masked"):
                            assert row["outside_reports"] == 0
                        values.append(int(events.sum()))
                        verified += 1
                states.add(row["initial"])
            assert len(states) == 1
            check.append(values)
        assert check == group["deliveries"]
        counts = np.array(check)
        assert counts.sum(0).tolist() == [group["arm_totals"][a] for a in arms]
        i = np.random.default_rng(254197).integers(len(check),size=(20000,len(check)))
        fixed = counts[:,0] - counts[:,1]
        free = counts[:,2] - counts[:,3]
        for key, delta in zip(("assigned_live_minus_masked","unrestricted_live_minus_masked","assigned_minus_unrestricted_effect"),
                              (fixed,free,fixed-free), strict=True):
            stats = group["contrasts"][key]
            np.testing.assert_array_equal(delta, stats["seed_differences"])
            np.testing.assert_allclose(np.mean(delta), stats["mean"])
            np.testing.assert_allclose(np.percentile(np.mean(delta[i],axis=1),[2.5,97.5]),stats["ci95"])
    assert verified == len(list(folder.glob("*.npz"))) == 116
    return verified


def verify_receiver():
    folder = WORK / "receiver_payload_cpu"
    density = load(folder / "density_results.json")
    cross = load(folder / "results.json")
    assert density["checkpoint_hashes"] == cross["checkpoint_hashes"]
    with ZipFile(OUT/"RSS_Modal_full_evidence.zip") as archive:
        for seed, digest in cross["checkpoint_hashes"].items():
            assert digest == sha(archive.read(f"e1/full/{seed}/train/checkpoint.pt"))
    for name, digest in density["hashes"].items():
        assert sha((folder/name).read_bytes()) == digest
    paths = [folder/"run.py", WORK/"followup/two_bay/run_probe.py"]
    paths += [WORK/"v8/icra_paper1_experiments/src/icra_privacy"/p for p in ("model.py","privacy.py")]
    for path in paths:
        assert cross["code"][path.name] == sha(path.read_bytes())
    assert cross["design_hash"] == sha((folder/"protocol.json").read_bytes())
    def records(name):
        return list(csv.DictReader(io.StringIO((folder/name).read_text(encoding="utf-8"))))
    blocks = records("density_blocks.csv")
    masked = {}
    for r in blocks:
        k = (r["gate"],r["seed"],r["block"])
        matched = masked.setdefault(k, {})
        assert r["channel"] not in matched
        matched[r["channel"]] = int(r["accepted"])
    assert len(masked) == 256
    assert all(set(v) == {"truthful","permuted"} and len(set(v.values())) == 1 for v in masked.values())
    seeds = records("density_checkpoints.csv")
    for arm in density["arms"]:
        members = [r for r in seeds if (r["channel"],r["gate"]) == (arm["channel"],arm["gate"])]
        assert len(members) == 8 and sum(int(r["accepted"]) for r in members) == arm["accepted"]
        np.testing.assert_allclose(np.mean([float(r["steps"]) for r in members]),arm["steps"])
    trajectories = records("simulator_trajectories.csv")
    assert len(trajectories) == 48 and all(int(r["delivered"]) and int(r["delivery_time"]) == len(r["actions"].split()) for r in trajectories)
    return {"checkpoints":len(cross["checkpoint_hashes"]),"reward_confirmed_trajectories":len(trajectories),"matched_density_blocks":len(masked)}


def verify_tex():
    body = (OUT/"RSS_peer_message_results.tex").read_text(encoding="utf-8")
    tables = (OUT/"RSS_verified_tables.tex").read_text(encoding="utf-8")
    assert (OUT/"RSS_peer_message_figure.pdf").is_file() and r"\input{RSS_verified_tables.tex}" in body
    labels = re.findall(r"\\label\{([^}]+)\}",body+tables)
    assert len(labels) == len(set(labels)) and set(re.findall(r"\\ref\{([^}]+)\}",body+tables)) <= set(labels)
    for template, inner in re.findall(r"\\begin\{tabular\}\{([lr]+)\}(.*?)\\end\{tabular\}",tables,re.S):
        lines = [line for line in inner.splitlines() if line.strip().endswith(r"\\")]
        assert lines and all(line.count("&") == len(template)-1 for line in lines)
    assert tables.count(r"\begin{table}") == tables.count(r"\end{table}") == 4
    return {"table_count":4,"references_resolved":True,"column_counts_checked":True}


if __name__ == "__main__":
    assert __debug__
    result = {"ownership_new_traces":verify_ownership(),"receiver":verify_receiver(),"tex_structural_checks":verify_tex()}
    print(json.dumps(result,indent=2))
