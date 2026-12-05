"""Recompute the held-out privacy diagnosis from native actions, events and rewards."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WINDOWS = (2, 5, 10)
DEV_ARMS = tuple(f"{family}_{w}" for family in ("rr", "gaussian") for w in WINDOWS)
ARMS = ("masked", "clean_dense", "native", "rr", "gaussian", "scramble",
        "clean_rr_slot", "clean_gaussian_slot", "same_clock_rr")
CONTRASTS = (
    ("native", "masked"), ("clean_dense", "masked"),
    ("rr", "native"), ("rr", "scramble"), ("rr", "gaussian"), ("rr", "same_clock_rr"),
    ("rr", "masked"), ("gaussian", "masked"), ("same_clock_rr", "masked"),
    ("clean_rr_slot", "masked"), ("clean_gaussian_slot", "masked"),
    ("rr", "clean_rr_slot"), ("gaussian", "clean_gaussian_slot"),
)
METRICS = ("edges", "broadcasts", "nonblank", "semantic_hits", "genuine_nonblank", "admitted")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_trace(path):
    data = path.read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as trace:
        r = json.loads(trace["row"].item())
        a, e, rew = (trace[key] for key in ("actions", "events", "rewards"))
        require(a.shape == (500,4) and e.shape == (500,) and rew.shape == (500,4), f"Wrong trace shape: {path}")
        require(np.issubdtype(a.dtype, np.integer) and np.all((a >= 0) & (a <= 4)), f"Invalid RWARE actions: {path}")
        require(np.all(np.isfinite(e)) and np.all(e >= 0) and np.all(e == np.floor(e)), f"Invalid team events: {path}")
        require(np.array_equal(rew, np.repeat(e[:,None],4,axis=1)), f"Event count and native reward disagree: {path}")
        require(int(e.sum()) == int(r["deliveries"]), f"Receipt count mismatch: {path}")
        replacements = trace["replacements"]
        require(replacements.ndim == 2 and replacements.shape == (int(e.sum()),4), f"Invalid queue replacement log: {path}")
        require(np.all((replacements[:,0] >= 0) & (replacements[:,0] < 500)),f"Invalid replacement time: {path}")
        require(np.all((replacements[:,1] >= 0) & (replacements[:,1] < 4)),f"Invalid request slot: {path}")
        require(np.all(replacements[:,2] != replacements[:,3]),f"Unchanged shelf replacement: {path}")
        require(np.array_equal(np.bincount(replacements[:,0],minlength=500), e),f"Queue events disagree: {path}")
        signals, keys = trace["signal_counts"], trace["signal_keys"].tolist()
        require(signals.shape == (500,5) and len(set(keys)) == 5, f"Invalid radio counts: {path}")
        require(np.all(signals >= 0), f"Negative radio count: {path}")
        for col,key in enumerate(keys):
            require(int(signals[:,col].sum()) == r.get(key,0),f"Radio summary mismatch: {path}")
        require(np.all(signals[:,keys.index("admitted")] <= 6),f"Too many admitted pairs: {path}")
        w = r["window"]
        slots = np.array([j*500//w for j in range(w)],dtype=int)
        broadcasts = np.zeros(500,np.int32)
        broadcasts[slots] = 4
        require(np.array_equal(signals[:,keys.index("broadcasts")],broadcasts),f"Incorrect broadcast clock: {path}")
        hashes = {f"{k}_sha256":digest(arr.tobytes()) for k, arr in (("actions",a),("events",e),("rewards",rew))}
        for key, seen in hashes.items():
            if key in r:
                require(r[key] == seen, f"Array digest mismatch: {path}, {key}")
        for key in ("initial", "layout_sha"):
            require(isinstance(r.get(key), str) and bool(r[key]), f"Missing {key}: {path}")
        # Normalize dtypes for cross-arm identity checks.
        arrays = (a.astype(np.int16),e.astype(np.int32))
    return r, arrays, dict(sha256=digest(data), **hashes)


def read_split(root, split, expected_arms, expected_count):
    rows, arrays, manifest = {}, {}, {}
    for path in sorted((root/"runs"/split).glob("*.npz")):
        row, raw, hashes = read_trace(path)
        key = (int(row["seed"]), row["arm"])
        require(key not in rows, f"Duplicate {split} cell {key}")
        rows[key], arrays[key] = row, raw
        manifest[path.relative_to(root).as_posix()] = hashes
    seeds = sorted({s for s,_ in rows})
    require(len(seeds) == expected_count, f"{split} has {len(seeds)} resets; expected {expected_count}")
    require(set(rows) == {(s,a) for s in seeds for a in expected_arms}, f"{split} includes missing/extra arms")
    for s in seeds:
        require(len({rows[s,a]["initial"] for a in expected_arms}) == 1, f"Different starts on reset {s}")
    layouts = {r["layout_sha"] for r in rows.values()}
    require(len(layouts) == 1, f"{split} should use one warehouse layout")
    return seeds, rows, arrays, manifest, layouts.pop()


def check_selection(root, dev_rows, dev_seeds):
    selection = json.loads((root/"selection.json").read_bytes())
    means, selected = {}, {}
    for family in ("rr", "gaussian"):
        scores = []
        for w in WINDOWS:
            arm = f"{family}_{w}"
            values = [int(dev_rows[s,arm]["deliveries"]) for s in dev_seeds]
            means[arm] = dict(total=sum(values), mean=float(np.mean(values)), by_seed=values)
            scores.append(sum(values))
        best = WINDOWS[int(np.argmax(scores))]
        require(int(selection[f"{family}_w"]) == best, f"Development-only {family} selection mismatch")
        selected[family] = best
    return means, selected


def interval(x, draws):
    lower, upper = np.quantile(x[draws].mean(axis=1),[0.025,0.975])
    return [float(lower),float(upper)]


def selected_window(arm, selected):
    if arm in ("rr","clean_rr_slot","scramble"):
        return selected["rr"]
    if arm in ("gaussian","clean_gaussian_slot"):
        return selected["gaussian"]
    if arm in ("native","same_clock_rr","clean_dense"):
        return 500
    return 0


def run(root):
    ds, dev, _, dev_hash, prior_layout = read_split(root,"dev",DEV_ARMS,8)
    seeds, rows, raw, test_hash, final_layout = read_split(root,"heldout",ARMS,32)
    require(set(ds).isdisjoint(seeds), "Development and held-out seeds overlap")
    require(prior_layout != final_layout, "The held-out layout has the development layout's fingerprint")
    plan = json.loads((root/"protocol.json").read_bytes())
    for label, ids in (("development",ds),("heldout",seeds)):
        first, size = plan[label]["first_seed"],plan[label]["count"]
        require(ids == list(range(first, first+size)),f"Unexpected {label} episode manifest")
    require(final_layout == digest((root/"heldout_layout.txt").read_text().strip().encode()),"Wrong held-out geometry")
    sources = json.loads((root/"run_manifest.json").read_bytes())["sources"]
    source_digest = digest(json.dumps(sources,sort_keys=True).encode())
    for name,expected in sources.items():
        require(digest((root.parents[1]/name).read_bytes())==expected,f"Changed study source {name}")
    require(all(row["source_receipt"] == source_digest for row in list(dev.values())+list(rows.values())),
            "Source identities changed between experiments")
    dev_scores, chosen = check_selection(root,dev,ds)
    bootstrap = np.random.default_rng(70031).integers(len(seeds),size=(20000,len(seeds)))
    arm_summary, deltas = {}, {}
    metrics_rows = []
    checkpoints = [int(rows[s,"native"]["checkpoint_seed"]) for s in seeds]
    require(Counter(checkpoints) == {6201+i:4 for i in range(8)}, "Incorrect checkpoint cycle")
    require(checkpoints == [6201+i%8 for i in range(32)], "Unexpected checkpoint assignment")
    deliveries = {}
    for arm in ARMS:
        group = [rows[s,arm] for s in seeds]
        v = np.asarray([int(r["deliveries"]) for r in group])
        deliveries[arm] = v
        metrics = {}
        for key in METRICS:
            if all(key in r and isinstance(r[key], (float,int)) for r in group):
                require(all(r[key]>=0 and int(r[key]) == r[key] for r in group), f"Invalid metric {key}")
                metrics[key] = int(sum(r[key] for r in group))
        report = dict(total=int(v.sum()), mean=float(v.mean()), ci95=interval(v,bootstrap),
                      positive_episodes=int((v>0).sum()), minimum=int(v.min()), maximum=int(v.max()),
                      opportunities_per_sender=selected_window(arm,chosen), metrics=metrics)
        arm_summary[arm] = report
        for s,obs in zip(seeds,group,strict=True):
            metrics_rows.append(dict(seed=s,arm=arm,deliveries=int(obs["deliveries"]),
                                     initial=obs["initial"],layout_sha=obs["layout_sha"],
                                     checkpoint_seed=obs.get("checkpoint_seed",""),
                                     **{k:obs.get(k,"") for k in METRICS}))
    for first, second in CONTRASTS:
        d = deliveries[first] - deliveries[second]
        deltas[f"{first} minus {second}"] = dict(mean=float(d.mean()),ci95=interval(d,bootstrap),
            wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),by_seed=d.tolist())
    same_actions, same_events, changed_actions, changed_event_steps = 0,0,0,0
    for seed in seeds:
        native_actions,native_events = raw[seed,"native"]
        local_actions,local_events = raw[seed,"masked"]
        action_mismatch = np.count_nonzero(native_actions != local_actions)
        event_mismatch = np.count_nonzero(native_events != local_events)
        same_actions += int(action_mismatch==0)
        same_events += int(event_mismatch==0)
        changed_actions += int(action_mismatch)
        changed_event_steps += int(event_mismatch)
    require("edges" in arm_summary["native"]["metrics"], "Native unordered edge count is missing")
    edges = arm_summary["native"]["metrics"]["edges"]
    require(edges <= len(seeds)*6*500,"Native unordered edges exceed available pairs")
    collapse = dict(same_actions_episodes=same_actions, same_events_episodes=same_events,
                    changed_actions=changed_actions, robot_actions=len(seeds)*500*4,
                    changed_event_steps=changed_event_steps, team_steps=len(seeds)*500,
                    native_accepted_unordered_edges=edges, eligible_edges=len(seeds)*500*6)
    out = dict(dev_layout=prior_layout,heldout_layout=final_layout,dev_seeds=ds,seeds=seeds,
               checkpoint_seeds=checkpoints,development=dev_scores,selected_release_counts=chosen,
               arms=arm_summary,paired_effects=deltas,native_vs_masked=collapse,
               uncertainty="20,000 paired percentile bootstrap draws, seed 70031, entire held-out reset as the unit. Pointwise 95% intervals condition on this layout, policy and checkpoint assignments. A zero-width interval over identical observations describes the sample.",
               interpretation="The dispatch and navigator are frozen. Native denotes the V8 private channel attached to this controller, not its original five-action PPO policy. Clean slot arms are unperturbed references for the sparse encoder and clock. The study compares channel designs with different accounting inequalities and the same upper episode epsilon. It has no adaptive versus fixed allocation intervention.")
    (root/"diagnosis_results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (root/"diagnosis_episodes.csv").open("w",encoding="utf-8",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(metrics_rows[0]))
        writer.writeheader()
        writer.writerows(metrics_rows)
    inputs = {p:digest((root/p).read_bytes()) for p in ("analyse.py","selection.json")}
    (root/"trace_verification.json").write_text(json.dumps(dict(traces={**dev_hash,**test_hash}, inputs=inputs),indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(selected=chosen,native_vs_masked=collapse,
                          arms={k:v["total"] for k,v in arm_summary.items()},
                          effects={k:[v["mean"],*v["ci95"]] for k,v in deltas.items()}),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    run(parser.parse_args().root)
