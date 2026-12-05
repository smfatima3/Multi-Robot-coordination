"""Write the warehouse experiment table, evidence archive and plain-language report."""
import hashlib
import json
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"outputs"
LABELS = {
    "masked":"Reports masked",
    "clean_dense":"Clean reports at every step",
    "native":"Original private V8 radio",
    "rr":"Private categorical shelf reports",
    "gaussian":"Private Gaussian shelf reports",
    "scramble":"Scrambled private categorical reports",
    "clean_rr_slot":"Clean reports at the categorical clock",
    "clean_gaussian_slot":"Clean reports at the Gaussian clock",
    "same_clock_rr":"Private categorical reports at every step",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    r = json.loads((HERE/"diagnosis_results.json").read_bytes())
    arms, contrasts = r["arms"],r["paired_effects"]
    W = r["selected_release_counts"]
    native = r["native_vs_masked"]
    competence = arms["clean_dense"]["positive_episodes"]>=16 and arms["clean_dense"]["mean"]>=1
    prediction = native["native_accepted_unordered_edges"]==0 and native["changed_actions"]==native["changed_event_steps"]==0
    names = ("rr minus native","rr minus scramble")
    rescue = all(contrasts[n]["ci95"][0]>0 for n in names)
    strong = contrasts["rr minus gaussian"]["ci95"][0]>0
    clean = contrasts["clean_dense minus masked"]["ci95"][0]>0
    names = [("Native actions and events equal masking, with zero admitted links",prediction),
             ("Clean dense controller competence",competence),
             ("Positive lower interval for clean dense reports versus masking",clean),
             ("Positive lower intervals for categorical versus native and scrambled",rescue),
             ("Positive lower interval for categorical versus tuned Gaussian",strong)]
    text = ["Held-out four-robot privacy diagnosis","3 December 2026","",
            "Evaluation used one new warehouse geometry and 32 matched episode starts. Eight original-layout development starts selected the release count for each task-informed sender. Every episode lasted 500 steps. The trained components, scripted navigation and rack ownership remained fixed on the held-out map.",
            "",f"Selected release counts per sender were {W['rr']} for categorical randomized response and {W['gaussian']} for Gaussian one-hot reports. Development totals for 2, 5 and 10 releases, respectively, follow.",
            "Categorical: "+", ".join(str(r["development"][f"rr_{w}"]["total"]) for w in (2,5,10)),
            "Gaussian: "+", ".join(str(r["development"][f"gaussian_{w}"]["total"]) for w in (2,5,10)),
            "","Held-out requested-shelf deliveries","Condition | Total | Mean per 500 steps | Episodes with >=1 delivery"]
    for k,label in LABELS.items():
        a = arms[k]
        text.append(f"{label} | {a['total']} | {a['mean']:.3f} | {a['positive_episodes']}/32")
    text.extend(["","Paired contrasts in additional deliveries per 500 steps","Contrast | Mean | 95% paired interval"])
    for pair,stat in contrasts.items():
        a,b = pair.split(" minus ")
        lo,hi=stat["ci95"]
        text.append(f"{LABELS[a]} minus {LABELS[b]} | {stat['mean']:+.3f} | [{lo:.3f}, {hi:.3f}]")
    text.extend(["","Recorded mechanism predictions and success criteria",*(f"{'Met' if val else 'Unmet'} | {name}" for name,val in names),"",
        f"The native private receiver admitted {native['native_accepted_unordered_edges']:,} of {native['eligible_edges']:,} possible unordered links. It differed from masking in {native['changed_actions']:,} of {native['robot_actions']:,} actions and {native['changed_event_steps']:,} of {native['team_steps']:,} per-step team delivery counts.",
        "The competent dispatch controller used the original frozen V8 private radio plus a fixed rack-location readout for admitted messages. Raw shelf information was available only to each robot locally. The original actor was replaced. A synthetic admitted-message test exercised the readout. Zero observed edges is consistent with the analytical gate prediction under the stated Gaussian assumptions. The observed count alone cannot verify a probability near 1e-8.",
        "", "Radio content and release opportunity",
        "For sparse and categorical arms the denominator below is nonblank sender inputs. A hit requires the transmitted rack to equal the exact encoded rack. This is an evaluator metric, distinct from a shelf still being requested at receipt or a robot delivering that shelf. The privacy cap applies to the ideal sampler with hidden coins and a sender transcript, conditional on other inputs. Robot motions and public reproduction seeds are outside that deployment claim. Both mechanisms respect a common epsilon=20, delta=1e-5 ceiling. Categorical randomized response also has a pure epsilon guarantee. The bounds do not specify equal actual disclosure."])
    for k in ("rr","gaussian","scramble","clean_rr_slot","same_clock_rr"):
        m = arms[k]["metrics"]
        text.append(f"{LABELS[k]} | {m['semantic_hits']} exact genuine hits / {m['genuine_nonblank']} genuine nonblank inputs | {m['nonblank']} nonblank outputs / {m['broadcasts']} packets")
    text.extend(["","All intervals resample full reset IDs (20,000 replicates), conditional on this layout, policy, mechanisms and checkpoint assignment. A confidence interval spanning zero is inconclusive. A scrambled channel can harm dispatch through false positives. Beating scrambling alone does not show restoration relative to masking. The clean sparse comparisons isolate the combined restriction to a single recent rack and a public clock. A difference from dense clean need not be attributable to privacy noise alone. The experiment tests fixed-budget radio designs. An advantage of adaptive allocation would require an explicit adaptive-versus-fixed comparison.",
        "","Reproduction","From the extracted archive root with the dependency versions in work/privacy_diagnosis/run_manifest.json, run the commands below. Use Python with assertions enabled. Running the collector with the supplied traces verifies and reuses them. For a fresh simulation use another extraction without the runs subdirectory; keep the frozen protocol, layout and selection receipt.",
        "python work/privacy_diagnosis/check_shelf_radio.py","python work/privacy_diagnosis/check_native_radio.py","python work/privacy_diagnosis/run.py --workers 2","python work/privacy_diagnosis/analyse.py","python work/privacy_diagnosis/publish.py",
        "","The included archive contains individual actions, queue-replacement events, independent native reward vectors, per-step link and broadcast counts, condition totals, paired intervals, original model weights and input hashes. Every reported result was collected locally on CPU."])
    follow = json.loads((HERE/"clock_content/results.json").read_bytes())
    assert set(r["seeds"]).isdisjoint(follow["seeds"]) and follow["layout_sha"] == r["heldout_layout"]
    text.extend(["","Fresh clean-channel follow-up","The sparse clean control in the primary study motivated this second experiment. On 32 fresh starts of the same held-out map, the frozen controller used either five or 500 public transmission times. At either clock, each sender drew from the same recent foreign-owned shelf sightings and sent either the freshest coordinate or all candidate coordinates. All messages were clean. Each condition's total team deliveries follows."])
    for key,total in follow["totals"].items():
        text.append(f"{key} | {total} shelves | {total/len(follow['seeds']):.3f} per episode")
    text.append("Fresh paired effects in deliveries per episode, with pointwise 95% paired-reset intervals")
    for key,item in follow["effects"].items():
        lo,hi=item["ci95"]
        text.append(f"{key} | {item['mean']:+.3f} | [{lo:.3f}, {hi:.3f}]")
    text.extend(["The 'all' arm permits variable-length clean packets and measures the value of timely information. It cannot be compared at equal privacy or equal transmitted bytes. The two cohorts remain separate. The four primary-study clean controls also differed in recent-memory scope and shelf eligibility; the follow-up matches both within its factorial comparisons.",
                 "Fresh control reproduction: python work/privacy_diagnosis/clock_content.py. To collect from scratch, also exclude work/privacy_diagnosis/clock_content/runs from the second extraction. Re-run publish.py after the primary and follow-up analyses."])
    report = OUT/"RSS_privacy_diagnosis.txt"
    report.write_text("\n".join(text)+"\n",encoding="utf-8")
    table=[r"\begin{table}[t]",r"\centering",r"\caption{Team deliveries in a held-out four-robot warehouse. Every arm uses the same 32 starts and 500-step horizon. Clean slot rows retain the public clock and the one-rack payload.}",r"\label{tab:privacy-diagnosis-fleet}",r"\small",r"\begin{tabular}{lrr}",r"\hline",r"Channel & Total & Mean \\",r"\hline"]
    for k,label in LABELS.items():
        table.append(f"{label} & {arms[k]['total']} & {arms[k]['mean']:.2f} "+r"\\")
    table+= [r"\hline",r"\end{tabular}",r"\end{table}"]
    table+= ["",r"\begin{table}[t]",r"\centering",r"\caption{Clean shelf messages on 32 fresh starts of the held-out map. Totals are requested shelves delivered over the same paired starts. Both encoders use the same foreign-owned shelf sightings.}",r"\label{tab:clean-clock-content}",r"\small",r"\begin{tabular}{lrr}",r"\hline",r"Releases per episode & One shelf & All candidates \\",r"\hline"]
    for count in (5,500):
        table.append(f"{count} & {follow['totals'][f'one_{count}']} & {follow['totals'][f'all_{count}']} "+r"\\")
    table+= [r"\hline",r"\end{tabular}",r"\end{table}"]
    tabfile=OUT/"RSS_privacy_diagnosis_table.tex"
    tabfile.write_text("\n".join(table)+"\n",encoding="utf-8")
    files = [p for p in HERE.glob("*") if p.is_file() and p.suffix in (".json",".txt",".py",".csv")]
    files += list((HERE/"runs").glob("*/*.npz"))
    assert len([p for p in files if p.suffix==".npz"])==336
    follow_files=list((HERE/"clock_content/runs/heldout").glob("*.npz"))
    assert len(follow_files)==160
    files+=follow_files+list((HERE/"clock_content").glob("*.json"))
    files += [ROOT/"work/warehouse_colab_pilot"/n for n in ("ownership.py","ownership_protocol.json")]
    files += [ROOT/"outputs"/n for n in ("RSS_four_robot_dispatch_pilot.ipynb","RSS_four_robot_dispatch_pilot_evidence.zip","RSS_Modal_full_evidence.zip")]
    files += [ROOT/"work/modal_job/inputs/ICRA_experimentation_v8.zip",report,tabfile]
    from plot_results import plot
    files.append(plot())
    files += list((ROOT/"work/v8/icra_paper1_experiments/src/icra_privacy").glob("*.py"))
    target = OUT/"RSS_privacy_diagnosis_evidence.zip"
    temp = target.with_suffix(".tmp.zip")
    hashes = {}
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            name=p.relative_to(ROOT).as_posix()
            data=p.read_bytes()
            hashes[name]=sha(data)
            z.writestr(name,data)
        z.writestr("manifest.json",json.dumps(hashes,indent=2))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and all(sha(z.read(n))==h for n,h in hashes.items())
    temp.replace(target)
    print(f"{target.name}: {sha(target.read_bytes())}")


if __name__=="__main__":
    main()
