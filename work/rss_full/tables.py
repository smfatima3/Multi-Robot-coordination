"""Produce a readable view of the archived estimates without fitting or selecting models."""
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
TITLES = {
    4: "Visibility and the value of reading",
    5: "Arrival rates",
    7: "Rack reservations",
    8: "Privacy budget per sender",
    9: "Active transmission",
}
LABELS = {
    "full_peer_weak_local_pp": "Private gain, full peer and weak local visibility",
    "full_peer_full_local_pp": "Private gain, full visibility for both",
    "weak_minus_full_local_pp": "Gain under weak minus full local visibility, full peer visibility",
    "interaction_pp": "Difference of differences",
    "volume_per_shift": "Volume difference per shift",
    "interior_minus_d50_pp": "Interior average gain minus gain at period 50",
    "interior_minus_d13_pp": "Interior average gain minus gain at period 13",
    "reserved_minus_pooled_pp": "Reserved minus pooled, private packets",
}


def interval(x):
    return f"{x['estimate']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"


def write_tables():
    output = ["# Warehouse experiment tables", "",
              "Service differences are in percentage points. Volume differences are deliveries per 500 actions. "
              "Primary intervals have 95% simultaneous coverage within each study by Bonferroni adjustment. "
              "The descriptive gain for each policy uses its matched masked condition and a pointwise 95% interval.",
              "", "The [separate guided-aisle results](e6/README.md) cover E6. "
              "See the [protocol](protocol.md) for the planned contrasts and the [archive guide](README.md) for verification.", "",
              "Codes **all**, **local** and **proposed** denote private accept-all, local fallback and the frozen selective rule. "
              "**Truth** uses clean messages. **p** and **l** give peer and local visibility percentages. "
              "**d** is the interarrival period in actions and **b** is the per-sender privacy cap.", ""]
    for study, title in TITLES.items():
        source = HERE / "data" / f"e{study}.json"
        if not source.exists():
            continue
        report = json.loads(source.read_bytes())
        output.extend([f"## E{study}. {title}", "",
                       f"{report['starts']} paired starts and {report['shifts']:,} shifts. "
                       f"[Estimates](data/e{study}.json) · [Compressed per-start data](data/e{study}.jsonl.gz)", "",
                       "| Primary comparison | Estimate [interval] | Criterion | Met |",
                       "|---|---:|---|:---:|"])
        for key, item in report["primary"].items():
            label = LABELS.get(key, key.removesuffix("_pp").replace("_", " "))
            output.append(f"| {label} | {interval(item)} | {item['criterion']} | {'Yes' if item['passed'] else 'No'} |")
        extra = {4: "Addressed reads | Changed targets", 5: "Requests due per shift",
                 7: "Duplicate pursuits | Blocked candidates", 8: "Truthful packets (%) | True positives retained (%)",
                 9: "Broadcasts per shift | Queries per shift | Mean peak sender charge"}[study]
        output.extend(["", f"| Condition | On time / due | On time (%) | Gain vs. masking [interval] | Deliveries / shift | {extra} |",
                       "|---|---:|---:|---:|---:|" + "---:|" * (extra.count("|")+1)])
        for arm, row in report["totals"].items():
            other = report["vs_masked_pointwise"].get(arm)
            gain = interval(other["pp"]) if other else "Reference"
            if study == 4:
                values = [row["addressed_reads"], row["changed_target"]]
            elif study == 5:
                values = [f"{row['due']/row['n']:.2f}"]
            elif study == 7:
                values = [row["duplicates"], row["blocked_candidates"]]
            elif study == 8:
                values = [f"{100*row['truth_matches']/row['packets']:.2f}",
                          f"{100*row['positive_matches']/row['positive_truth']:.2f}" if row['positive_truth'] else "—"]
            else:
                values = [f"{row['packets_per_shift']:.2f}", f"{row['requests_per_shift']:.2f}",
                          f"{row['sum_max_charge']/row['n']:.2f}"]
            output.append(f"| {arm} | {row['on']:,} / {row['due']:,} | {row['on_time_pct']:.2f} | "
                          f"{gain} | {row['per_shift']:.2f} | " + " | ".join(map(str, values)) + " |")
        output.append("")
    (HERE / "tables.md").write_text("\n".join(output), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write_tables()
