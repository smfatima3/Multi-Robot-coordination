"""Render the paper-facing correction from the frozen old and new receipts."""
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "deadline_rss"
OUT = HERE.parents[1] / "outputs" / "deadline_clock_revision"


def load(path):
    return json.loads(path.read_bytes())


def interval(estimate, scale=100):
    if estimate["lo"] is None:
        return "interval unavailable"
    m,lo,hi = (estimate[k]*scale for k in ("mean","lo","hi"))
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    old = load(OLD / "analysis.json")
    new = load(HERE / "analysis.json")
    forensics = load(HERE / "clock_forensics.json")
    matched = load(HERE / "matched_clock.json")
    audit = load(HERE / "audit.json")
    physical = [load(HERE / f"physics_{p.name}.json") for p in (OLD,HERE)]
    cells = forensics["cells"]
    c = cells["e2/original/original/proposed"]
    a = cells["e2/original/original/all"]
    f = forensics["e1_original_focal"]
    old_gate = old["design"]["best_gate"]
    new_gate = new["design"]["best_gate"]
    v = audit["counts"]
    shift = new["e2"]
    transfer = new["e3"]["new_congestion"]
    suite = sum(int(s["n"]) for s in new["e3"].values())
    lines = [
        "Clock correction for the RSS warehouse deadline experiments",
        "",
        "The original adapter placed a native delivery at its action index. For an order released at 0 with a 60-action window, it credited the result of action 61 as timely. It also excluded orders due when the 500th action finished. The old fingerprint checks reproduced this behavior because the original scorer and auditor shared its convention.",
        "",
        "The corrected clock records both delivery and native event time at the end of the action. Releases and readings occur before the next action. Every due order with a deadline through elapsed time 500 enters the denominator, including unserved orders. A focal order must still have at least one action available. The private broadcasting schedule and native physical task are the same.",
        "",
        "Effect on the original observations",
        "",
        f"On the same {c['starts']} deployment starts the proposed rule originally met {c['old_on']}/{c['old_due']} deadlines and accept-all met {a['old_on']}/{a['old_due']}. The old denominator omitted {c['at_horizon']} jobs due at shift end. Holding trajectories fixed, {c['late_by_one']} proposed and {a['late_by_one']} accept-all services lost credit, while {c['on_at_horizon']} and {a['on_at_horizon']} newly observed end-of-shift services earned credit.",
        f"With the original fitted model and the corrected decision clock on those exact starts, proposed met {matched['totals']['proposed']['on']}/{c['fixed_due']} and accept-all met {matched['totals']['all']['on']}/{c['fixed_due']}. The difference was {(matched['totals']['proposed']['on']-matched['totals']['all']['on'])/c['fixed_due']*100:+.2f} percentage points. A changed admission with an available report required {len(matched['effective_gate_changes'])} forward replay(s) across the proposed, all, local and masked policies. Unchanged effective admissions imply the same subsequent physical actions by deterministic replay.",
        f"In the original E1 study {f['expired_at_read']} of {f['original_focal_opportunities']} selected decisions had zero elapsed actions left. Reassigning their focal tickets requires replay and relabeling. Rescoring just the original focal tickets changed {f['old_focal_effect_label_changed']} binary paired-effect labels.",
        "",
        "Fresh corrected experiments",
        "",
        "The original six split seed ranges were shifted by 1,000,000 before the rerun. Development refit the same model family. Validation selected comparators and sample sizes using the original power rule. Labels, eligibility and denominators used the corrected clock throughout. The differences between the original and fresh results reflect the clock, the new training sample and independent evaluation starts. Only the matched comparison above isolates the clock on the original deployment cohort.",
        f"E1 used {sum(x['starts'] for x in new['e1']['exposure'])} independent starts. There were {v['e1_opportunities']} eligible decisions, with {v.get('e1_blank',0)} blank opportunities. Opening a receiver once saved {v.get('e1_saved',0)} deadlines and lost {v.get('e1_lost',0)}. The high-minus-low difference was {interval(new['e1']['high_minus_low'])} percentage points, compared with {interval(old['e1']['high_minus_low'])} in v1. Compared at matched admission coverage with {new['design']['best_simple']}, the predicted-high difference was {interval(new['e1']['high_minus_matched_simple'])} points.",
        f"E2 used {shift['n']} independent starts. Proposed met {shift['totals']['proposed']['on']}/{shift['totals']['proposed']['due']}, accept-all met {shift['totals']['all']['on']}, {new_gate} met {shift['totals'][new_gate]['on']} and masked met {shift['totals']['masked']['on']}. Proposed minus accept-all was {interval(shift['contrasts']['all_on'])} points. Proposed minus {new_gate} was {interval(shift['contrasts'][new_gate+'_on'])} points. Proposed minus masked was {interval(shift['contrasts']['masked_on'])} points. Throughput relative to accept-all changed by {interval(shift['contrasts']['all_volume'],1)} deliveries per shift.",
        f"E3 used {suite} independent starts across four controller-layout pairs. On {transfer['n']} starts with both the new layout and alternate dispatcher, proposed met {transfer['totals']['proposed']['on']}/{transfer['totals']['proposed']['due']} and {new_gate} met {transfer['totals'][new_gate]['on']}. The difference was {interval(transfer['contrasts'][new_gate+'_on'])} points. Throughput changed by {interval(transfer['contrasts'][new_gate+'_volume'],1)} deliveries per shift. The original study selected {old_gate} on its own validation set.",
        f"The prespecified prediction, deployment and transfer decisions were {new['primary_pass']}. Square brackets give paired, within-load bootstrap intervals with 95% simultaneous family coverage for the primary comparisons. The model and both geometries were simulated. A zero-width bootstrap interval in a sparse subgroup only reports the variation found in the sample.",
        "",
        "Verification",
        "",
        f"Reconstruction covered {v['arm_trajectories']} corrected full policy trajectories and {v['replayed_single_slot_forks']} explicit forks including development. The original and corrected native runner each reproduced 12 full trajectories locally.",
        f"A separate stock-RWARE check replayed {physical[0]['trajectories']} original and {physical[1]['trajectories']} corrected action sequences without installing the experimental queue adapter. It verified {sum(p['totals']['deliveries'] for p in physical)} native shelf arrivals and {sum(p['totals']['gate_inputs'] for p in physical)} pre-read receiver inputs and radio packets across these samples.",
        "The single-order experiment uses a one-based count of completed actions, and the continuous selected-decision replay uses exactly 100 action indices. Their older endpoints are independent of the deadline adapter. The evidence from the controlled single-order task and retrospectively selected decisions applies within those designs.",
        "",
        "The accompanying tables show all eight deployment policies, all four transfer settings, throughput and paired intervals. The original and corrected trace files, manifests, tests, reproduction commands and this report are included in the evidence archive."
    ]
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"RSS_clock_correction.txt").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
