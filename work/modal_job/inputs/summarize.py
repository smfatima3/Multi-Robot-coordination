import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())


def csv_out(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def summarize(root, profile):
    spec = PROTOCOL[profile]
    records = []
    costs = {}
    per_seed = []
    for seed in spec["training_seeds"]:
        folder = root / profile / str(seed) / "evaluation"
        verified = json.loads((folder/"verified.json").read_text())
        for arm in PROTOCOL["arms"]:
            cell = json.loads((folder/f"{arm}.json").read_text())
            rows = cell["episodes"]
            trace = folder/f"{arm}.npz"
            assert hashlib.sha256(trace.read_bytes()).hexdigest() == cell["trace_sha256"]
            with np.load(trace,allow_pickle=False) as data:
                ids = [10000000 + 1000*seed + i for i in range(spec["episodes_per_seed"])]
                assert data["episode_ids"].tolist() == [r["episode_seed"] for r in rows] == ids
                assert data["action"].shape == (500,len(ids),4)
                assert [r["deliveries"] for r in rows] == data["deliveries"].sum(0).tolist()
                assert all(r["arm"]==arm and r["training_seed"]==seed and r["steps"]==500 for r in rows)
                if arm != "random":
                    assert all(r["checkpoint_sha256"]==verified["checkpoint"]["checkpoint_sha256"] for r in rows)
                    assert data["live_graph"].sum() == sum(r["edges"] for r in rows)
                    assert np.count_nonzero(data["action_live"]!=data["action_masked"]) == sum(r["same_state_action_changes"] for r in rows)
            records.extend(rows)
            costs[seed,arm] = cell["native_forward_batch_ms_median"]
            per_seed.append(dict(training_seed=seed,arm=arm,episodes=len(rows),steps=sum(r["steps"] for r in rows),
                deliveries=sum(r["deliveries"] for r in rows),throughput=float(np.mean([r["throughput"] for r in rows]))))
    csv_out(root/profile/"episodes.csv",records)
    csv_out(root/profile/"seeds.csv",per_seed)
    summaries = []
    for arm in PROTOCOL["arms"]:
        rows = [r for r in records if r["arm"] == arm]
        count = lambda k: sum(r[k] for r in rows)
        row = dict(arm=arm,episodes=len(rows),steps=count("steps"),deliveries=count("deliveries"),
                   positive_episodes=sum(r["deliveries"]>0 for r in rows),throughput=count("deliveries")/count("steps"),
                   blocked_forward=count("blocked_forward"),noop_actions=count("noop"))
        if arm != "random":
            for k in ("eligible_pairs","edges","steps_any_edge","receivers","nonempty_receivers","nonzero_aggregates","steps_nonzero",
                      "same_state_action_changes","same_state_team_changes","live_shuffle_action_changes","clean_edges","graph_overlap","graph_union"):
                row[k] = count(k)
            row["clipped_by_layer"] = np.sum([r["clip_counts"] for r in rows],axis=0).tolist()
            row["median_of_seed_median_native_batch_ms"] = float(np.median([costs[s,arm] for s in spec["training_seeds"]]))
        summaries.append(row)
    effects = []
    for a,b in [("clean_live","clean_masked"),("private_live","private_masked"),("clean_live","clean_shuffled"),
                ("private_live","private_shuffled"),("clean_live","random")]:
        diffs = []
        for seed in spec["training_seeds"]:
            rows = [r for r in records if r["training_seed"]==seed]
            lhs = {r["episode_seed"]:r for r in rows if r["arm"]==a}
            rhs = {r["episode_seed"]:r for r in rows if r["arm"]==b}
            assert lhs.keys()==rhs.keys() and all(lhs[i]["initial_state_sha256"]==rhs[i]["initial_state_sha256"] for i in lhs)
            diffs.append(float(np.mean([lhs[i]["throughput"]-rhs[i]["throughput"] for i in lhs])))
        se = stats.sem(diffs)
        ci = stats.t.interval(0.95,len(diffs)-1,loc=np.mean(diffs),scale=se) if se>0 else (None,None)
        effects.append(dict(live=a,reference=b,training_seeds=spec["training_seeds"],seed_differences=diffs,
                            mean_difference=float(np.mean(diffs)),ci_low=ci[0],ci_high=ci[1]))
    csv_out(root/profile/"arms.csv",summaries)
    csv_out(root/profile/"effects.csv",effects)
    (root/profile/"summary.json").write_text(json.dumps(dict(arms=summaries,effects=effects),indent=2,allow_nan=False))
    return summaries,effects


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("profile",choices=("pilot","full"))
    args = p.parse_args()
    summarize(args.root,args.profile)
