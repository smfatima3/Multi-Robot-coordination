"""Render transparent supplementary counts and a manuscript abstract after the audit."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUTPUTS=HERE.parents[1]/"outputs"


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
          f"The original dispatcher was evaluated on 128 prediction and 128 separate operational starts. Transfer used {sum(v['n'] for v in data['e3'].values())} further starts across four dispatcher-layout pairs.",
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
    abstract=(
        "When Do Private Peer Reports Help Warehouse Robots Meet Delivery Deadlines?\n\n"
        "A rack can arrive before a warehouse shift ends and still miss the order that needed it. "
        "We measure when a private peer report changes timely rack service in simulated goods-to-person fulfillment. "
        "Across 768 paired single-order dispatches, private reports increased on-time delivery by 36.5 percentage points when only peers had advance rack information, and by 2.1 points when the carrier had an 80%-reliable local cue. "
        "In a continuously replenished warehouse, we identified 182 decisions where the report corrected the chosen rack. The specified order arrived within 100 steps in 175 paired replays with the report and 142 with it withheld. "
        "We then tested whether robots could identify valuable reports before reading them, using local sightings, public rack geometry and time remaining. In prospective workloads with independently fixed order arrivals and deadlines, "
        f"the rule changed the on-time completion rate by {m:+.2f} percentage points against accepting every private report (simultaneous 95% interval {l:+.2f} to {u:+.2f}). "
        f"With a new layout and a second dispatcher, the difference versus the validation-selected local-information rule was {x:+.2f} points ({y:+.2f} to {z:+.2f}). "
        "The results connect private reports to service of individual orders and quantify the limits of predicting these benefits from information available to the receiver before it reads a report.\n")
    (OUTPUTS/"RSS_title_and_abstract.txt").write_text(abstract,encoding="utf-8")


if __name__=="__main__":
    main()
