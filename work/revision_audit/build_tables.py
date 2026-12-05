"""Regenerate the RSS manuscript inserts from the completed evaluation artifacts."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
WORK = ROOT / "work"
PILOT_SHA = "267877a3c42e6a821b2804cd6071f968ffc5671bd1e4548589b63d1f6da84c08"
PILOT_RUN = "rss-four-robot-xh_8znul"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def native_results():
    arms = {r["arm"]: r for r in csv_rows(OUT / "RSS_Modal_arms.csv")}
    episodes = csv_rows(OUT / "RSS_Modal_episodes.csv")
    paired = defaultdict(dict)
    for row in episodes:
        paired[int(row["training_seed"]), int(row["episode_seed"])][row["arm"]] = row
    assert len(episodes) == 1792 and len(paired) == 256
    for rows in paired.values():
        assert rows.keys() == arms.keys() and len({r["initial_state_sha256"] for r in rows.values()}) == 1
        assert rows["clean_live"]["deliveries"] == rows["clean_masked"]["deliveries"]
    for arm, stats in arms.items():
        rows = [group[arm] for group in paired.values()]
        assert sum(int(r["deliveries"]) for r in rows) == int(stats["deliveries"])
        assert sum(int(r["deliveries"]) > 0 for r in rows) == int(stats["positive_episodes"])
        assert all(int(r["steps"]) == 500 for r in rows)
    return arms


def readout_results():
    path = WORK / "receiver_payload_cpu"
    receipt = json.loads((path / "results.json").read_text())
    per_seed = csv_rows(path / "checkpoints.csv")
    arms = {}
    for row in receipt["arms"]:
        key = (row["W"], row["gate"], row["payload"])
        rows = [r for r in per_seed if (int(r["W"]), r["gate"], r["payload"]) == key]
        assert len({r["seed"] for r in rows}) == len(rows) == 8
        for field in ("accuracy", "steps"):
            assert abs(mean(float(r[field]) for r in rows) - row[field]) < 1e-10
        for field in ("accepted", "attempted"):
            assert sum(int(r[field]) for r in rows) == row[field]
        arms[key] = row
    assert len(arms) == 12
    return arms, receipt


def pilot_results(archive):
    with ZipFile(archive) as bundled:
        assert bundled.testzip() is None
        result = bundled.read("results.json")
        assert hashlib.sha256(result).hexdigest() == "2499c1b7b18fa6e01857e7ed6bd95d8d2c8dbaf74f8d0460dea059543391b8d4"
        report = json.loads(result)
        rows = list(csv.DictReader(io.StringIO(bundled.read("heldout.csv").decode())))
        trace_ids = [(int(r["seed"]), r["arm"], r["actions_sha256"], r["events_sha256"]) for r in rows]
        assert hashlib.sha256(json.dumps(trace_ids).encode()).hexdigest() == PILOT_SHA == bundled.read("receipt.txt").decode().strip()
    matched = defaultdict(dict)
    for row in rows:
        matched[int(row["seed"])][row["arm"]] = row
    assert len(rows) == 120 and len(matched) == 20
    for arm, stats in report["arms"].items():
        values = [int(group[arm]["deliveries"]) for group in matched.values()]
        assert (sum(values), mean(values)) == (stats["total"], stats["mean"])
    assert all(len(set(r["initial"] for r in group.values())) == 1 for group in matched.values())
    for label, effect in report["effects"].items():
        left, right = label.split(" minus ")
        diffs = [int(group[left]["deliveries"]) - int(group[right]["deliveries"]) for _, group in sorted(matched.items())]
        assert diffs == effect["differences"] and mean(diffs) == effect["mean"]
    return report, rows


def table(caption, label, spec, header, rows):
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{" + caption + "}",
             r"\label{" + label + "}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{" + spec + "}", r"\hline", header + r" \\", r"\hline"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def produce_tables(native, readouts, pilot):
    native_rows = []
    for arm, name in [("clean_live", "Clean live"), ("clean_masked", "Clean masked"),
                      ("clean_shuffled", "Clean shuffled"), ("private_live", "Private live"),
                      ("private_masked", "Private masked"), ("private_shuffled", "Private shuffled"),
                      ("random", "Uniform random")]:
        stats = native[arm]
        native_rows.append([name, stats["deliveries"], stats["positive_episodes"],
                            f'{int(stats["deliveries"])/int(stats["episodes"]):.4f}'])
    native_table = table(
        "Requested shelves delivered by the original four-robot V8 policies. Each condition includes 256 episodes of 500 steps (32 resets per training seed).",
        "tab:rss-v8-native", "lrrr", "Condition & Total & Episodes $>0$ & Mean/episode", native_rows)
    readout_rows = []
    for window, release in [(0, "Clean"), (500, "$W{=}500$"), (1, "$W{=}1$")]:
        for gate, naming in [("original", "Native"), ("open", "Open")]:
            individual = readouts[window, gate, "individual"]
            shelf = readouts[window, gate, "global"]
            assert individual["attempted"] == shelf["attempted"] and individual["accepted"] == shelf["accepted"]
            rate = 100 * individual["accepted"] / individual["attempted"]
            readout_rows.append([release, naming, f"{rate:.2f}", f'{100*shelf["accuracy"]:.3f}',
                                 f'{individual["steps"]:.3f}', f'{shelf["steps"]:.3f}'])
    readout_table = table(
        r"Two-bay dispatch using frozen V8 encoders. Rows show the percentage of scout messages admitted, first-target accuracy with the shelf payload (\%), and mean delivery steps for each payload. Self-state accuracy was 50\% throughout. $W$ is the number of releases in the budget calibration. Only the dispatch release affects the decision.",
        "tab:rss-v8-dispatch", "llrrrr", "Release & Gate & Admit & Acc. & Self & Shelf", readout_rows)
    labels = {"dense_clean": "Clean dense", "masked": "Masked", "dense_scrambled": "Scrambled dense",
              "sparse_clean": "Clean sparse", "sparse_private": "Private sparse",
              "unrestricted_local": "Local, unrestricted racks"}
    pilot_rows = [[label, str(pilot["arms"][key]["total"]), f'{pilot["arms"][key]["mean"]:.2f}']
                  for key, label in labels.items()]
    pilot_table = table(
        "Four-robot dispatch pilot. All six conditions used the same 20 held-out resets of one warehouse layout, with 500 steps per episode. The last row removes rack ownership as well as communication.",
        "tab:rss-warehouse-pilot", "lrr", "Condition & Deliveries & Mean/episode", pilot_rows)
    return "\n\n".join([native_table, readout_table, pilot_table]) + "\n"


def control_results():
    density = json.loads((WORK / "receiver_payload_cpu/density_results.json").read_bytes())
    comparison = {r["channel"]:r for r in density["arms"] if r["gate"] == "threshold_zero"}
    real, perm = comparison["truthful"], comparison["permuted"]
    assert real["accepted"] == perm["accepted"] and real["opportunities"] == perm["opportunities"]
    reduced = perm["steps"] - real["steps"]
    text = (r"\paragraph{Holding accepted links fixed.} In a post hoc sensitivity check at $W=500$, "
            f"lowering the cosine threshold to zero admitted {real['accepted']:,} of {real['opportunities']:,} "
            f"links. Keeping the same admission decisions while permuting the shelf payload across balanced "
            f"opposite-request twins changed mean delivery time by {reduced:.4f} steps in favor of the truthful payload. "
            r"The forced-open receiver also produced less than 0.004 steps of benefit on this design.")
    follow = json.loads((WORK / "warehouse_colab_pilot/ownership/results.json").read_bytes())["groups"]
    fresh = follow["fresh"]
    earlier = follow["pilot_addendum"]
    assert set(fresh["seeds"]).isdisjoint(earlier["seeds"])
    rows = []
    for name, label in [("assigned","Assigned"), ("unrestricted","Unrestricted")]:
        outcome = fresh["contrasts"][name+"_live_minus_masked"]
        rows.append([label, str(fresh["arm_totals"][name+"_live"]), str(fresh["arm_totals"][name+"_masked"]),
                     f'{outcome["mean"]:+.2f}', f'$[{outcome["ci95"][0]:.2f},{outcome["ci95"][1]:.2f}]$'])
    tab = table(r"Fresh four-robot cohort on the same layout. Live and masked columns are total deliveries over 24 resets. Effects are additional deliveries per 500 steps, with 95\% paired-reset percentile intervals.",
                "tab:rss-rack-roles","lrrrr",r"Racks & Live & Masked & Effect & 95\% interval",rows)
    change = fresh["contrasts"]["assigned_minus_unrestricted_effect"]
    old = earlier["contrasts"]["unrestricted_live_minus_masked"]
    text += (r"\par We then froze the controller and crossed rack ownership with message availability on 24 fresh "
             r"paired resets of the same four-robot layout (Table~\ref{tab:rss-rack-roles}). "
             f"The assigned-minus-unrestricted difference in the live-message effect was {change['mean']:.2f} "
             f"deliveries per episode ($[{change['ci95'][0]:.2f},{change['ci95'][1]:.2f}]$). "
             f"A separate post hoc completion of the original 20-reset design yielded {old['mean']:+.2f} "
             f"deliveries for unrestricted live versus unrestricted masked ($[{old['ci95'][0]:.2f},{old['ci95'][1]:.2f}]$).")
    ledger_dir = WORK / "adaptive_dispatch"
    ledger_file = ledger_dir / "two_order_results.csv"
    recorded_hash = json.loads((ledger_dir/"two_order_receipt.json").read_bytes())["sha256"][ledger_file.name]
    assert hashlib.sha256(ledger_file.read_bytes()).hexdigest() == recorded_hash
    ledger = {r["arm"]:r for r in csv_rows(ledger_file) if (r["epsilon"],r["release_count"],r["urgent_weight"]) == ("20","1","0.75")}
    adaptive = ledger["adaptive_customer"]
    priority = ledger["fixed_priority_slots"]
    assert all(adaptive[k] == priority[k] for k in adaptive if k != "arm")
    text += (r"\paragraph{Equal-budget encoding control.} A separate constructed two-order test used public priority, "
             r"two independent service stations, a single dispatch release and a 3:1 urgent-to-ordinary weighting. "
             f"The best fixed customer split averaged {float(ledger['best_fixed_customer']['weighted_steps']):.2f} weighted steps. "
             f"Adaptive customer shares and a fixed split with the urgent order always encoded first both averaged "
             f"{float(adaptive['weighted_steps']):.2f}. With noise coupled by priority rank, both encodings give "
             r"identical decoded orders in every draw. The restricted field assignment accounts for the apparent gain.")
    text = text.replace(r".\paragraph{Equal-budget", ".\n\n"+r"\paragraph{Equal-budget")
    return tab, text


def produce_insert(native, readouts, receipt, pilot, rows):
    original = (WORK / "followup/peer_message_results.tex").read_text(encoding="utf-8")
    preserved, tail = original.split(" Demonstrating an effect on the original V8", 1)
    assert "full-budget" in tail
    preserved = preserved.replace("peer_effect_figure.pdf", "RSS_peer_message_figure.pdf")
    preserved = preserved.replace("On 32 matched resets of the original small warehouse",
                                  "In an earlier scripted pilot on 32 matched resets of the original small warehouse")
    clean = native["clean_live"]
    private = native["private_live"]
    strict = readouts[500, "original", "global"]
    clean_saved = readouts[0, "open", "individual"]["steps"] - readouts[0, "open", "global"]["steps"]
    contrast = next(c for c in receipt["interactions"] if c["W"] == 500 and c["metric"] == "steps")
    primary = pilot["effects"]["dense_clean minus masked"]
    scramble = pilot["effects"]["dense_clean minus dense_scrambled"]
    sparse = pilot["effects"]["sparse_private minus sparse_clean"]
    labels = list(zip(*(pair for age in pilot["training_counts"] for pair in age)))
    negative, positive = map(sum, labels)
    assert negative == 0
    n_dispatch = sum(int(r["dispatches"]) for r in rows if r["arm"] == "dense_clean")
    n_change = pilot["arms"]["dense_clean"]["changed_dispatches"]
    text = rf"""

\paragraph{{Full-budget policy evaluation.}}
We evaluated eight independent clean-trained V8 PPO checkpoints, each trained for
2,002,944 steps, on paired four-robot warehouse resets (Table~\ref{{tab:rss-v8-native}}).
Every learned condition delivered {native["clean_live"]["deliveries"]} shelves in {clean["episodes"]} episodes.
Uniform random actions delivered {native["random"]["deliveries"]}. Clean live and masked delivery counts
agreed in every paired episode. On clean live trajectories, masking peer input changed
{int(clean["same_state_action_changes"]):,} of {int(clean["receivers"]):,} same-state greedy robot actions.
The private live receiver admitted {private["edges"]} of {int(private["eligible_pairs"]):,} potential
unordered links. The near-zero delivery rate limits what these checkpoints can establish about
coordination. The clean policy failed the prespecified competence criterion for no-peer retraining.

\paragraph{{Which peer information reaches dispatch?}}
For each full-budget checkpoint we fitted a nearest-centroid dispatch readout on development
distances 4, 6 and 8, then tested it on distances 5, 9 and 13. A scripted navigator
executed each possible first destination in {receipt["test_states"]} balanced held-out states,
yielding {receipt["physical_test_trajectories"]} physical trajectories. The probe replaced the
native actor. We crossed the native cosine gate ($\tau=0.90$) or a forced-open gate with the
sender's self-state or local shelf-patch embedding (Table~\ref{{tab:rss-v8-dispatch}}).
Under an open clean link, the shelf payload saved {clean_saved:.0f} steps relative to self-state.
With equal privacy shares across three layers, sender $\epsilon=20$, $\delta=10^{{-5}}$ and
$W=500$, the native gate admitted {strict["accepted"]} of {strict["attempted"]:,} checkpoint--state--noise
evaluations per payload. We integrated the forced-open Gaussian readout analytically.
Opening the gate with the shelf payload saved {contrast["interaction"]:.4f} additional steps
relative to opening it with self-state. The one-release sensitivity analysis concentrates
the entire budget at dispatch.

\paragraph{{Held-out four-robot dispatch pilot.}}
In a separate pilot we fitted a table of candidate-shelf validity by report age and
distance on eight development resets. Every one of the {positive:,} labeled candidates
was a current request. The posterior therefore reflects observation counts in each bin.
Navigation and rack ownership were scripted. On clean held-out runs, the fitted dispatch
rule deviated from the nearest-candidate teacher on {n_change} of {n_dispatch:,} choices.
With fixed rack ownership, dense clean reports increased deliveries by {primary["mean"]:.2f}
per episode over masking (95\% paired-reset bootstrap interval
$[{primary["ci"][0]:.2f},{primary["ci"][1]:.2f}]$) and by {scramble["mean"]:.2f} over scrambled
coordinates ($[{scramble["ci"][0]:.2f},{scramble["ci"][1]:.2f}]$).
All intervals in this pilot condition on one fitted controller and one layout.
Unrestricted local rack access achieved the highest observed mean (Table~\ref{{tab:rss-warehouse-pilot}}).
On the sparse five-release schedule, fixed-budget randomized response changed the mean
by {sparse["mean"]:.2f} deliveries versus the corresponding clean sparse channel
($[{sparse["ci"][0]:.2f},{sparse["ci"][1]:.2f}]$). This pilot isolates the contribution of
accurate dense shelf reports under assigned rack responsibilities. The effect of adaptive
privacy allocation on warehouse deliveries remains an open question.

\input{{RSS_verified_tables.tex}}
"""
    return preserved + text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-evidence", type=Path)
    options = parser.parse_args()
    archive = options.pilot_evidence or WORK / f"warehouse_colab_pilot/runs/{PILOT_RUN}_evidence.zip"
    if options.pilot_evidence is None and not archive.exists():
        archive = OUT / "RSS_four_robot_dispatch_pilot_evidence.zip"
    native = native_results()
    readouts, receipt = readout_results()
    pilot, rows = pilot_results(archive)
    extra_table, extra_text = control_results()
    insert = produce_insert(native, readouts, receipt, pilot, rows)
    insert = insert.replace(r"\input{RSS_verified_tables.tex}", extra_text+"\n\n"+r"\input{RSS_verified_tables.tex}")
    for filename, content in [("RSS_verified_tables.tex", produce_tables(native, readouts, pilot)+"\n"+extra_table+"\n"),
                              ("RSS_peer_message_results.tex", insert)]:
        (OUT / filename).write_text(content, encoding="utf-8", newline="\n")
        print(filename)


if __name__ == "__main__":
    main()
