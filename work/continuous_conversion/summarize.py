"""Analyze retrospective, paired one-report omissions in frozen warehouse trajectories."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / "outputs"
LAYOUTS = {"original": 903100, "side": 904100}
N_STARTS = 64
DRAWS = 20_000
BOOT_SEED = 83271
TIME_LABELS = ("served in both, earlier with report", "only with report", "equal time in both", "unserved in both",
               "served in both, later with report", "only with omission")
DIFF_LABELS = ("more", "equal", "fewer")
OUTCOMES = ("focal_100", "other_100", "team_100", "focal_500", "other_500", "team_500")


def read_receipts():
    files = sorted((HERE / "runs/heldout").rglob("*.json"))
    expected = {HERE / "runs/heldout" / name / f"{seed}.json" for name, low in LAYOUTS.items()
                for seed in range(low, low + N_STARTS)}
    assert set(files) == expected, (len(files), len(expected))
    receipts, hashes = [], {}
    for path in files:
        content = path.read_bytes()
        hashes[path.relative_to(HERE).as_posix()] = hashlib.sha256(content).hexdigest()
        doc = json.loads(content)
        assert (doc["layout"], doc["seed"]) == (path.parent.name, int(path.stem))
        seen = set()
        for r in doc["rows"]:
            t = r["t"]
            assert t in (0, 100, 200, 300, 400) and 0 <= r["robot"] < 4
            assert (t, r["robot"]) not in seen and r["shelf_id"] >= 1
            seen.add((t, r["robot"]))
            for arm in ("factual", "omitted"):
                time = r[arm + "_target_time"]
                assert time == -1 or t <= time < 500
                assert r[arm + "_target_100"] == int(t <= time < t + 100)
                assert r[arm + "_target_500"] == int(time >= t)
                assert 0 <= r[arm + "_target_100"] <= r[arm + "_window"] <= r[arm + "_total"]
                assert r[arm + "_total"] >= r[arm + "_target_500"]
        receipts.append(doc)
    return receipts, hashes


def timing(row):
    factual, omitted = row["factual_target_time"], row["omitted_target_time"]
    if omitted == -1:
        return "only with report" if factual >= 0 else "unserved in both"
    if factual == -1:
        return "only with omission"
    if factual == omitted:
        return "equal time in both"
    return "served in both, earlier with report" if factual < omitted else "served in both, later with report"


def counts_of_differences(diffs):
    values = np.asarray(diffs)
    return dict(more=int(np.sum(values > 0)), equal=int(np.sum(values == 0)), fewer=int(np.sum(values < 0)))


def contributions(row):
    vals = []
    for horizon, team in ((100, "window"), (500, "total")):
        focal_diff = row[f"factual_target_{horizon}"] - row[f"omitted_target_{horizon}"]
        team_diff = row["factual_" + team] - row["omitted_" + team]
        vals.extend((focal_diff, team_diff - focal_diff, team_diff))
    return vals


def estimate_intervals(receipts):
    # Resampling a start keeps together all of its potential omissions, including zero.
    blocks = {layout: np.zeros((N_STARTS, len(OUTCOMES) + 1), dtype=np.int64) for layout in LAYOUTS}
    for doc in receipts:
        block = blocks[doc["layout"]][doc["seed"] - LAYOUTS[doc["layout"]]]
        block[0] = len(doc["rows"])
        if doc["rows"]:
            block[1:] = np.sum([contributions(r) for r in doc["rows"]], axis=0)
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    replicates = np.zeros((DRAWS, len(OUTCOMES) + 1), dtype=np.int64)
    for array in blocks.values():
        for low in range(0, DRAWS, 1000):
            batch = rng.integers(0, N_STARTS, size=(1000, N_STARTS))
            replicates[low:low + 1000] += array[batch].sum(axis=1)
    assert np.all(replicates[:, 0] > 0)
    effect = replicates[:, 1:] / replicates[:, :1]
    ci = np.quantile(effect, (0.025, 0.975), axis=0)
    sums = sum(array.sum(axis=0) for array in blocks.values())
    return {name: dict(difference=int(sums[i+1]), per_decision=float(sums[i+1]/sums[0]),
                       lower=float(ci[0, i]), upper=float(ci[1, i])) for i, name in enumerate(OUTCOMES)}


def summarize(receipts):
    rows = [r for doc in receipts for r in doc["rows"]]
    effect_rows = np.array([contributions(r) for r in rows], dtype=int)
    margins = {}
    for horizon, team_label in ((100, "window"), (500, "total")):
        n = f"target_{horizon}"
        margins[str(horizon)] = dict(
            factual_focal=sum(r["factual_"+n] for r in rows),
            omitted_focal=sum(r["omitted_"+n] for r in rows),
            paired_focal=counts_of_differences([r["factual_"+n] - r["omitted_"+n] for r in rows]),
            paired_team=counts_of_differences([r["factual_"+team_label] - r["omitted_"+team_label] for r in rows]))
    timing_table = {}
    for label in TIME_LABELS:
        subset = [r for r in rows if timing(r) == label]
        timing_table[label] = counts_of_differences([r["factual_total"] - r["omitted_total"] for r in subset])
    assert sum(sum(cell.values()) for cell in timing_table.values()) == len(rows)
    layout_summary = {}
    for layout in LAYOUTS:
        docs = [doc for doc in receipts if doc["layout"] == layout]
        layout_rows = [r for d in docs for r in d["rows"]]
        layout_summary[layout] = dict(starts=len(docs), starts_contributing=sum(bool(d["rows"]) for d in docs),
                                     decisions=len(layout_rows),
                                     differences=dict(zip(OUTCOMES, np.sum([contributions(r) for r in layout_rows], axis=0).tolist())))
    intervals = estimate_intervals(receipts)
    assert [item["difference"] for item in intervals.values()] == effect_rows.sum(axis=0).tolist()
    by_distance = {}
    for label, near in (("8 cells or closer", True), ("Over 8 cells", False)):
        def in_group(r):
            assert r["distance"] >= 0
            return (r["distance"] <= 8) == near
        group = [r for r in rows if in_group(r)]
        starts = sum(any(in_group(r) for r in d["rows"]) for d in receipts)
        by_distance[label] = dict(decisions=len(group), starts=starts,
                                  differences=dict(zip(OUTCOMES, np.asarray([contributions(r) for r in group], dtype=int)
                                                       .reshape(-1, len(OUTCOMES)).sum(axis=0).tolist())))
    distance_coverage = all(d["decisions"] >= 20 and d["starts"] >= 12 for d in by_distance.values())
    return dict(n_decisions=len(rows), n_starts=len(receipts), n_starts_contributing=sum(bool(d["rows"]) for d in receipts),
                margins=margins, paired_differences=intervals, timing_vs_shift_deliveries=timing_table,
                layouts=layout_summary, distances=by_distance, distance_coverage=distance_coverage,
                draws=DRAWS, bootstrap_seed=BOOT_SEED)


def make_report(s):
    n = s["n_decisions"]
    lines = ["When does a better-informed rack choice yield an additional delivery?", "",
             f"Retrospective omission study on all {s['n_starts']} matched starts in the original continuous transfer test.",
             f"The private-report policy yielded {n} decisions in {s['n_starts_contributing']} starts where a report changed the chosen rack from no actionable requested shelf to an actionable requested shelf.",
             "Each paired replay withholds the incoming report payload from one receiver at one release. All later decisions follow the same frozen policy in their resulting states.",
             "The focal order is the request outstanding at that decision. Only its first native replacement counts toward focal service. Later requests for the same shelf count with other orders.", "",
             "Outcome horizon | Focal orders served with report / omission | Focal gains / ties / losses | Team gains / ties / losses"]
    for h, label in (("100", "Next 100 steps"), ("500", "By shift end")):
        d = s["margins"][h]
        def trio(counts):
            return " / ".join(str(counts[k]) for k in DIFF_LABELS)
        lines.append(f"{label} | {d['factual_focal']} / {d['omitted_focal']} | {trio(d['paired_focal'])} | {trio(d['paired_team'])}")
    lines.extend(["", "Effect of receiving the report per eligible better-informed decision [pointwise exploratory 95% interval]",
                  "Outcome | Next 100 steps | By shift end"])
    for key, label in (("focal", "Delivery of the focal order"), ("other", "Deliveries of all other orders"), ("team", "All team deliveries")):
        cells = []
        for h in (100, 500):
            d = s["paired_differences"][f"{key}_{h}"]
            cells.append(f"{d['per_decision']:+.3f} [{d['lower']:+.3f}, {d['upper']:+.3f}]")
        lines.append(" | ".join([label] + cells))
    lines.extend(["", "When the focal order was served | More team deliveries by shift end | Equal | Fewer | Decision pairs"])
    for key, d in s["timing_vs_shift_deliveries"].items():
        lines.append(" | ".join([key.capitalize()] + [str(d[k]) for k in DIFF_LABELS] + [str(sum(d.values()))]))
    if s["distance_coverage"]:
        lines.extend(["", "Descriptive view by predecision Manhattan distance to the reported rack",
                      "Rack distance in grid cells | Decisions | Distinct starts | Mean focal effect at 100 steps | Mean team effect at 100 steps | Mean team effect by shift end"])
        for label, d in s["distances"].items():
            cells = [f"{d['differences'][k] / d['decisions']:+.3f}" for k in ("focal_100", "team_100", "team_500")]
            lines.append(" | ".join([label, str(d["decisions"]), str(d["starts"])] + cells))
        lines.append("Distance measures grid separation, excluding turns, other robots and obstacles. These subgroup means are exploratory.")
    lines.extend(["", "Each omission is a separate counterfactual against its factual shift. Several decisions can share that shift. Counts across omissions cannot be added to obtain a fleet policy effect.",
                  "Intervals resample the 64 start clusters within each of two fixed layouts, including starts with zero such decisions, and reweight by the number of eligible decisions in each draw. Each pair stays intact.",
                  "Policy changes can alter later order generation, routing and reporting opportunities. Their combined consequences enter the team contrast. The conditioned sample isolates reports with an immediate correction and evaluates whether the focal order crossed each deadline. The design does not isolate a specific downstream cause or an exact mediator.",
                  "These exploratory comparisons use the same starts that motivated the question. A deployment rule would require predictors measured before the intervention and validation on fresh starts."])
    return "\n".join(lines) + "\n"


def main():
    receipts, hashes = read_receipts()
    s = summarize(receipts)
    s["receipt_sha256"] = hashes
    (HERE / "analysis.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "RSS_rack_choice_conversion.txt").write_text(make_report(s), encoding="utf-8")


if __name__ == "__main__":
    main()
