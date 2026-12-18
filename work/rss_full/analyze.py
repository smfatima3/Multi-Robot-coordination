"""Audit completed blocks, archive compact evidence and calculate paired intervals."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

import numpy as np

from study import HERE, START, BUDGETS, LOADS, conditions, digest, encode, manifest, workload, sim


DATA = HERE / "data"
LOCK = json.loads((HERE / "lock.json").read_bytes())
KEY = digest(encode(LOCK))


def store(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def read(study):
    expected = 128 if study == 4 else 64
    packed = DATA / f"e{study}.jsonl.gz"
    if packed.exists():
        raw = gzip.decompress(packed.read_bytes())
    else:
        parts = []
        for i in range(expected):
            f = HERE / "receipts" / f"e{study}" / f"{START[study]+i}.json.gz"
            parts.append(gzip.decompress(f.read_bytes()))
        raw = b"\n".join(parts) + b"\n"
    records = [json.loads(line) for line in raw.splitlines()]
    assert len(records) == expected
    for i, r in enumerate(records):
        assert r["study"] == study and r["lock"] == KEY and r["seed"] == START[study] + i
        assert r["period"] == (None if study == 5 else (22, 13)[i % 2])
    return records, packed, raw


def audit(records):
    ns = sim.previous.frozen_components()[0]
    env = ns["gym"].make("rware-small-4ag-v2", disable_env_checker=True, sensor_range=2,
        request_queue_size=4, observation_type=ns["ObservationType"].DICT,
        reward_type=ns["RewardType"].GLOBAL, normalised_coordinates=False,
        max_steps=500, max_inactivity_steps=500, msg_bits=0)
    try:
        for r in records:
            env.reset(seed=r["seed"])
            raw = env.unwrapped
            geo = ns["Layout"](raw.highways.copy(), raw.goals)
            initial = sim.fingerprint([sim.previous.map_text(raw), raw.grid.tolist(),
                                       [a.dir.value for a in raw.agents]])
            jobs = {}
            arms = r["arms"]
            spec = list(conditions(r["study"], r["period"]))
            assert set(arms) == {key for key, *_ in spec}
            for key, period, arm, opts in spec:
                a = arms[key]
                if period not in jobs:
                    jobs[period] = workload(r["seed"], period, raw, geo)
                ledger = jobs[period]
                assert initial == a["initial"] and sim.fingerprint(ledger) == a["offered"]
                times = a["completions"]
                paired = list(zip(ledger, times, strict=True))
                assert all(t == -1 or j["release"] < t <= 500 for j, t in paired)
                assert a["due"] == sum(j["due"] <= 500 for j in ledger)
                assert a["volume"] == sum(t > 0 for t in times)
                assert a["on"] == sum(0 < t <= j["due"] <= 500 for j, t in paired)
                assert a["packets"] == sum(a["sent"])
                assert len(a["slots"]) == 20
                for idx, row in enumerate(a["slots"]):
                    t, robot, focal, eligible, opened, count = row[:6]
                    assert t == idx//4*100 and robot == idx%4 and opened <= eligible
                    due = [(j["due"], j["id"]) for j, c in paired if j["owner"] == robot
                           and j["release"] <= t < j["due"] <= 500 and (c < 0 or c > t)]
                    assert focal == min(due, default=(0, -1))[1]
                    if arm == "masked":
                        assert not opened
                    if len(row) == 8 and row[6] != row[7]:
                        assert opened and count > 0
                cap = 2 if opts.get("schedule", "every") != "every" else 5
                assert len(a["sent"]) == 4 and max(a["sent"]) <= cap
                if cap == 5 or opts.get("schedule") in ("fixed", "late"):
                    assert a["sent"] == [cap]*4
                if arm != "truth":
                    assert math.isclose(a["max_charge"], opts.get("budget", 20)*max(a["sent"])/cap)
                if key.startswith("reserved_"):
                    assert a.get("duplicates", 0) == 0
            if r["study"] == 4:
                for level in (25, 100):
                    pair = [arms[f"p{v}_l{level}_masked"] for v in (25, 100)]
                    for field in ("actions", "completions"):
                        assert pair[0][field] == pair[1][field]
    finally:
        env.close()


def summarize(rows):
    counts = Counter()
    for row in rows:
        for k in ("due", "on", "volume", "packets", "queries", "truth_matches", "positive_truth",
                  "positive_matches", "targets", "duplicates", "blocked_candidates"):
            counts[k] += row.get(k, 0)
        for slot in row["slots"]:
            counts["eligible"] += slot[3]
            counts["opened"] += slot[4]
            counts["addressed_reads"] += int(slot[4] and slot[5] > 0)
            if len(slot) == 8:
                counts["changed_target"] += int(slot[6] != slot[7])
        if row["max_charge"] is not None:
            counts["sum_max_charge"] += row["max_charge"]
    return dict(counts, n=len(rows), on_time_pct=100*counts["on"]/counts["due"],
                per_shift=counts["volume"]/len(rows), packets_per_shift=counts["packets"]/len(rows),
                requests_per_shift=counts["queries"]/len(rows))


def weights(records):
    rng = np.random.default_rng(4800000 + records[0]["study"])
    w = np.ones((10001, len(records)), dtype=float)
    for period in sorted({r["period"] for r in records}, key=str):
        ids = [i for i, r in enumerate(records) if r["period"] == period]
        n = len(ids)
        w[1:, ids] = rng.multinomial(n, np.full(n, 1/n), size=10000)
    return w


def estimate(v, family=1, margin=0, equivalent=False):
    tail = .025 / family
    lo, hi = np.quantile(v[1:], (tail, 1-tail))
    decision = lo > -margin and hi < margin if equivalent else lo > margin
    return {"estimate": float(v[0]), "lo": float(lo), "hi": float(hi), "family": family,
            "criterion": f"inside +/-{margin}" if equivalent else f"lower > {margin}",
            "passed": bool(decision)}


def analyze(study):
    records, packed, raw = read(study)
    audit(records)
    w = weights(records)
    rates, volume, stats = {}, {}, {}
    for arm in records[0]["arms"]:
        rows = [r["arms"][arm] for r in records]
        m = w @ np.array([[v["on"], v["due"], v["volume"]] for v in rows], dtype=float)
        rates[arm] = 100*m[:, 0]/m[:, 1]
        volume[arm] = m[:, 2]/len(rows)
        stats[arm] = summarize(rows)
    primary, secondary = {}, {}
    if study == 4:
        def gain(p, l):
            return rates[f"p{p}_l{l}_all"] - rates[f"p{p}_l{l}_masked"]
        high = gain(100, 25)
        reliable = gain(100, 100)
        primary["full_peer_weak_local_pp"] = estimate(high, 5, 2)
        primary["full_peer_full_local_pp"] = estimate(reliable, 5, 2, True)
        primary["weak_minus_full_local_pp"] = estimate(high-reliable, 5)
        primary["interaction_pp"] = estimate(high-reliable-gain(25, 25)+gain(25, 100), 5)
        primary["volume_per_shift"] = estimate(volume["p100_l25_all"]-volume["p100_l25_masked"], 5, -1)
    elif study == 5:
        gains = {d: rates[f"d{d}_all"]-rates[f"d{d}_masked"] for d in LOADS}
        mid = (gains[32]+gains[22])/2
        for d in (50, 13):
            primary[f"interior_minus_d{d}_pp"] = estimate(mid-gains[d], 2)
    elif study == 7:
        effect = rates["reserved_all"]-rates["pooled_all"]
        masked = rates["reserved_masked"]-rates["pooled_masked"]
        primary["reserved_minus_pooled_pp"] = estimate(effect, 3)
        primary["interaction_pp"] = estimate(effect-masked, 3)
        primary["volume_per_shift"] = estimate(volume["reserved_all"]-volume["pooled_all"], 3, -1)
    elif study == 8:
        for b in BUDGETS:
            primary[f"b{b}_all_minus_masked_pp"] = estimate(rates[f"b{b}_all"]-rates["masked"], 6)
    elif study == 9:
        for active in ("pull", "trigger"):
            for baseline in ("fixed", "late"):
                primary[f"{active}_minus_{baseline}_pp"] = estimate(rates[active]-rates[baseline], 4)
    for arm in rates:
        baseline = "masked" if study in (8, 9) else arm.rsplit("_", 1)[0] + "_masked"
        if arm != baseline:
            secondary[arm] = {metric: estimate(values[arm]-values[baseline]) for metric, values in
                              (("pp", rates), ("volume_per_shift", volume))}
            for item in secondary[arm].values():
                item.pop("criterion")
                item.pop("passed")
    if not packed.exists():
        store(packed, gzip.compress(raw, mtime=0))
    report = dict(study=study, starts=len(records), shifts=len(records)*len(rates),
                  lock=KEY, data_sha256=digest(packed.read_bytes()), primary=primary,
                  vs_masked_pointwise=secondary, totals=stats)
    store(DATA / f"e{study}.json", (json.dumps(report, indent=2, sort_keys=True)+"\n").encode())
    print(f"E{study}: {len(records)} matched starts, {report['shifts']} shifts", flush=True)
    print(json.dumps(primary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("studies", type=int, nargs="*", default=list(START))
    args = parser.parse_args()
    assert __debug__ and LOCK == manifest()
    DATA.mkdir(exist_ok=True)
    for study in args.studies:
        analyze(study)
