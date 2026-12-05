"""Render transparent supplementary counts and a manuscript abstract after the audit."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUTPUTS=HERE.parents[1]/"outputs"/"deadline_clock_revision"


def numbers(contrast,factor=100):
    return tuple(contrast[k]*factor for k in ("mean","lo","hi"))


def interval(c,factor=100):
    m,l,u=numbers(c,factor)
    return f"{m:+.2f} [{l:+.2f}, {u:+.2f}]"


def main():
    data=json.loads((HERE/"analysis.json").read_bytes())
    audit=json.loads((HERE/"audit.json").read_bytes())
    design=data["design"]
    e1,e2,e3=data["e1"],data["e2"],data["e3"]["new_congestion"]
    src=OUTPUTS/"RSS_deadline_three_experiments.txt"
    txt=src.read_text(encoding="utf-8").split("\nDetailed evidence and interpretation\n")[0]
    rows=["Detailed evidence and interpretation","",
          f"The original dispatcher was evaluated on {sum(v['starts'] for v in e1['exposure'])} prediction and {e2['n']} separate operational starts. Transfer used {sum(v['n'] for v in data['e3'].values())} further starts across four dispatcher-layout pairs.",
          f"The fitted score used {json.loads((HERE/'model.json').read_bytes())['n_development_focal']} development opportunities. Validation selected {design['best_simple']} for matched reading coverage and {design['best_gate']} for whole-shift comparison.",
          f"The independent ledger audit checked {audit['counts']['arm_trajectories']} arm trajectories and {audit['counts']['replayed_single_slot_forks']} explicit individual receiver forks including development. Audit replay reproduced {audit['counts']['fresh_full_replays']} complete final trajectories on the local host.",
          f"On the held-out prediction trajectory {audit['counts']['e1_opportunities']} opportunities were eligible and had a predesignated ticket due within observation. {audit['counts']['e1_blank']} had no addressed rack report. Opening once rescued {audit['counts']['e1_saved']} focal deadlines and lost {audit['counts']['e1_lost']} relative to withholding. Opportunity-level totals do not equal shift policy effects.","",
          "Shift detail by preassigned workload. Every count below is aggregated over matched starts; unserved due jobs remain in the denominator. The median tardiness includes zero for on-time service and excludes unserved due jobs, which are counted separately.",
          "Cohort/layout/controller/load/policy | shifts | on time / due | total delivered | late served | due unserved | median tardiness of served due jobs (steps) | reading opportunities admitted | distinct reports received"]
    for label,v in audit["statistics"].items():
        rows.append(f"{label} | {v['starts']} | {v['on']}/{v['due']} | {v['volume']} | {v['late_served']} | {v.get('due_unserved',0)} | {v['median_tardiness_among_served_due_requests']} | {v['admissions']} | {v['nonblank_received']}")
    rows.extend(["","Each 500-step run of every private policy has twenty sender packets (five per sender). Receiver gating occurs before reading the packet. The production controller never sees shelf IDs from the scoring ledger. Public job owner, due time, robot pose and map are modeled as public by assumption. Privacy covers packet contents given those inputs.",
                 "Receiver decision latency, descriptive local CPU timing per eligible validation opportunity, in microseconds (median / mean). The short-rollout comparator uses memoized public-state calculations."])
    for arm,v in audit["decision_latency_local_validation"].items():
        rows.append(f"{arm} | {v['median_microseconds']:.2f} / {v['mean_microseconds']:.2f} | {v['count']} calls")
    rows.append("The simultaneous intervals refer to a family within each experiment. All three goals are needed for the proposed general operational claim. The numerical margins were research design targets. Both warehouses, both dispatchers, service windows and the order stream are simulated.")
    src.write_text(txt.rstrip()+"\n\n"+"\n".join(rows)+"\n",encoding="utf-8")
    equiv=e2["contrasts"]["all_on"]
    mixed=e3["contrasts"][design["best_gate"]+"_on"]
    m,l,u=numbers(equiv)
    x,y,z=numbers(mixed)
    vs_mask = e2["contrasts"]["masked_on"]
    delivered = e2["totals"]
    extra = delivered["proposed"]["on"]-delivered["masked"]["on"]
    gate_names = {"local":"local-information", "random":"randomized", "planner":"planning", "urgent":"urgency"}
    abstract=(
        "When Do Private Peer Reports Help Warehouse Robots Meet Delivery Deadlines?\n\n"
        "A warehouse robot choosing a rack can use its own sensor history or a private report from a peer. "
        "We measure how that decision affects timely deliveries in a four-robot warehouse simulation. "
        "Across 768 paired single-order starts, private reports raised on-time delivery by 36.5 percentage points when only peers had advance rack information and by 2.1 points when the carrier had an 80%-reliable local cue. "
        "In continuous operation, we replayed 182 decisions selected because a report corrected the rack choice. The target order arrived within 100 actions in 175 replays with the report and 142 with it withheld. "
        "We then trained a receiver to select reports using local sightings, public geometry and time remaining before an order was due. "
        f"Across {e2['n']} held-out shifts, the selective rule met {extra} additional deadlines among {delivered['proposed']['due']:,} due orders compared with masking, a gain of {vs_mask['mean']*100:.2f} percentage points (simultaneous 95% interval {vs_mask['lo']*100:.2f} to {vs_mask['hi']*100:.2f}). "
        f"Reading every eligible private report achieved a similar service rate. The difference for selective reading was {m:+.2f} points ({l:+.2f} to {u:+.2f}). "
        f"On a new layout with a second dispatcher, the difference against a {gate_names[design['best_gate']]} rule was {x:+.2f} points ({y:+.2f} to {z:+.2f}). "
        "Private reports can help robots meet deadlines. Their incremental value depends on the receiver's information, and predicting which reports to use in a running fleet remains open.\n")
    (OUTPUTS/"RSS_title_and_abstract.txt").write_text(abstract,encoding="utf-8")


if __name__=="__main__":
    main()
