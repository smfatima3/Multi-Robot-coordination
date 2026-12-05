"""Recheck sealed predictions, replay eight complete starts, and package the experiment."""
import hashlib
import json
import zipfile
from pathlib import Path

import audit_decisions
import experiment as sim

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"outputs"


def main():
    raw=HERE/"locked_cpu_run/runs/RSS_dispatch_heldout_evidence.zip"
    report=OUT/"RSS_prospective_dispatch_results.txt"
    table=OUT/"RSS_prospective_dispatch_results.tex"
    audit=audit_decisions.verify(raw)
    with zipfile.ZipFile(raw) as z:
        result=json.loads(z.read("results.json"))
        lock=json.loads(z.read("lock.json"))
        public=json.loads((OUT/"RSS_prospective_dispatch_lock.json").read_bytes())
        assert lock["source"]==sim.freeze_hash()==public["study_id"] and public["heldout_seeds"]==lock["seeds"]
        assert set(lock["seeds"]).isdisjoint(sim.PROTOCOL["sample"]["smoke_seeds"])
        correct,other=[],[]
        replayed=0
        for i,s in enumerate(lock["seeds"]):
            record=json.loads(z.read(f"cases/{s}.json"))
            assert record["scenario"]==sim.random_inputs(s)
            for route in record["routes"]:
                (correct if route["first"]==record["scenario"]["truth"] else other).append(route["steps"])
            if i%96==0:
                assert sim.evaluate(s)==record
                replayed+=4
    audit.update(replayed_routes=replayed,correct_first_time_range=[min(correct),max(correct)],
                 wrong_first_time_range=[min(other),max(other)],raw_archive_sha256=sim.digest(raw.read_bytes()))
    auditfile=HERE/"heldout_audit.json"
    auditfile.write_text(json.dumps(audit,indent=2))
    arm,cmp=result["arms"],result["comparisons"]
    lines=["When does a private peer report change a delivery?",f"Frozen study {lock['source']}","",
        "Three stationary scouts reported to one carrier in a four-rack RWARE dispatch. The same receiver, public map, release clock, random flips, tie rank and navigator were paired across conditions. The carrier either had a noisy advance assignment or had to rely on peers. A perfect assignment provided a secondary consistency check. Each scout sent a binary report once at dispatch with 80% truth probability and pure sender epsilon ln(4). Masked trials generated the same private packets and hid their payloads. Clean reports used the same clock and carried no privacy guarantee.",
        "", "The primary endpoint was one requested order delivered by step 34. A change of one on-time order per ten episodes was designated practically meaningful. Both primary paired intervals must satisfy their separate tests: local80 strictly inside (-0.10,+0.10); peer_only strictly above +0.10. Bonferroni-corrected exact intervals on paired win/loss probabilities provide simultaneous coverage of at least 95%. The 768 scenario seeds were the independent units.","",
        "Condition | Masked | Private | Clean | Unrelated | Private minus masked [interval]"]
    for c in ("local80","peer_only","local_exact"):
        it=cmp[c+"/private-masked"]
        vals=[str(arm[c+"/"+a]["on_time"]) for a in ("masked","private","clean","unrelated")]
        lines.append(f"{c} | "+" | ".join(vals)+f" | {it['mean']:+.4f} [{it['ci'][0]:+.4f},{it['ci'][1]:+.4f}]")
    lines+=["The exact-label result is secondary and uses a pointwise interval.","",
            f"Joint criterion passed: {result['both_pass']}",""]
    for c in ("local80","peer_only","local_exact"):
        it=cmp[c+"/private-masked"]
        lines.append(f"{c}: private messages changed the first target in {it['changed_target']} starts and first movement in {it['changed_first_motion']}. They corrected {it['corrected_target']} wrong initial choices and spoiled {it['spoiled_target']} correct choices. Every one of the {it['wins']} on-time gains and {it['losses']} on-time losses followed a change in the first target.")
        times=[arm[c+"/"+a]["mean_censored_steps"] for a in ("masked","private","clean")]
        lines.append(f"Mean steps per requested delivery (masked / private / clean): {times[0]:.2f} / {times[1]:.2f} / {times[2]:.2f}.")
    assert all(v["eventual"]==result["n"] for v in arm.values())
    lines+=["",f"All conditions eventually delivered the single requested shelf by step 110. Across all simulated routes a correct first rack took {min(correct)}–{max(correct)} steps to deliver; a wrong first rack took {min(other)}–{max(other)} steps. The prespecified 34-step horizon measures whether the carrier avoided a costly detour.",
            "Exact enumeration of the declared observation law gives private and masked first-rack accuracy of 61.6% and 25% for peer-only, and 81.44% and 80% for local80. Cue and mechanism reliabilities were known to the receiver by design.",
            "The service-window result is limited to this controlled single-order fixture and a fixed privacy budget. Role overlap, congestion, continuous order volume, unknown cue reliability and adaptive allocation were outside the test. Earlier 500-step fleet results measure a separate operating regime.",
            "",f"The independent auditor recomputed {audit['verified_frames']} decision records and intervals from {audit['verified_routes']} simulated trajectories. The publisher also replayed all four physical routes for every 96th seed ({replayed} routes) with exact actions and native delivery events.",
            "To inspect a fresh evidence extraction run python audit_decisions.py RSS_dispatch_heldout_evidence.zip. To reproduce, run the supplied notebook on CPU, or unpack the inner evidence ZIP and use python experiment.py --mode heldout --out replay. Run versions, source and protocol hashes, full decisions and per-seed traces are in the inner ZIP."]
    report.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tex=[r"\begin{table}[t]",r"\centering",r"\caption{Requested orders delivered by step 34 on 768 paired starts. Effects are private minus masked on-time deliveries per episode. Intervals provide simultaneous 95\% coverage for the two operating conditions.}",r"\label{tab:prospective-dispatch}",r"\small",r"\setlength{\tabcolsep}{3pt}",r"\begin{tabular}{lrrrr}",r"\hline",r"Carrier cue & Masked & Private & Clean & Effect [interval] \\",r"\hline"]
    for c,name in [("local80",r"80\% reliable"),("peer_only","Absent")]:
        it=cmp[c+"/private-masked"]
        nums=[str(arm[c+"/"+a]["on_time"]) for a in ("masked","private","clean")]
        effect=f"{it['mean']:+.3f}\\,[{it['ci'][0]:.3f},{it['ci'][1]:.3f}]"
        tex.append(" & ".join([name,*nums,"$"+effect+"$"])+r" \\")
    tex+= [r"\hline",r"\end{tabular}",r"\end{table}"]
    table.write_text("\n".join(tex)+"\n",encoding="utf-8")
    final=OUT/"RSS_prospective_dispatch_evidence.zip"
    files=[raw,report,table,auditfile,HERE/"audit_decisions.py",HERE/"analytic.py",OUT/"RSS_prospective_dispatch_lock.json",OUT/"RSS_prospective_dispatch_Colab.ipynb"]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with zipfile.ZipFile(final.with_suffix(".partial"),"w",zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p,p.name)
        z.writestr("manifest.json",json.dumps(hashes,indent=2))
    with zipfile.ZipFile(final.with_suffix(".partial")) as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in hashes.items())
    final.with_suffix(".partial").replace(final)
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
