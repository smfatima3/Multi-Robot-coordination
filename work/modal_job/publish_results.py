"""Publish the verified Modal archive alongside readable results in delivery units."""
import hashlib
import csv
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

from verify_evidence import verify


def publish(path, destination):
    if not __debug__:
        raise RuntimeError("Results require Python assertions")
    with zipfile.ZipFile(path) as z:
        findings = verify(z)
        status = findings["state"]
        e2 = json.loads(z.read("e2/effects.json")) if findings["E2_episodes"] else None
        episodes = list(csv.DictReader(io.StringIO(z.read("e1/full/episodes.csv").decode())))
        delivery = {arm:{(r["training_seed"],r["episode_seed"]):int(r["deliveries"]) for r in episodes if r["arm"] == arm}
                    for arm in ("clean_live","clean_masked")}
        assert delivery["clean_live"].keys() == delivery["clean_masked"].keys()
        changed = sum(value != delivery["clean_masked"][key] for key,value in delivery["clean_live"].items())
        live = next(row for row in findings["arms"] if row["arm"] == "clean_live")
        action_rate = 100*live["same_state_action_changes"]/live["receivers"]
        report = ["# RSS warehouse peer-message experiment", "",
                  f"Masking clean peer messages changed {action_rate:.2f}% of same-state robot actions. "
                  f"It changed the number of requested shelves delivered in {changed} of 256 paired episodes. "
                  + ("The experiment establishes that the policy used peer messages in some decisions. "
                     "It provides no evidence that those messages improved warehouse delivery throughput." if changed == 0 else ""), "",
                  "Eight independently trained V8 hierarchical actor–critic policies each received 2,002,944 PPO training steps. "
                  "For each policy, 32 held-out initial states were paired across seven 500-step conditions. "
                  "Each episode used four robots in RWARE 2.0.0, a request queue of four, and a sensor radius of two.", "",
                  "| Condition | Requested shelves delivered | Episodes with a delivery / 256 | Deliveries per 500-step episode |",
                  "|---|---:|---:|---:|"]
        for row in findings["arms"]:
            report.append(f"| {row['arm'].replace('_',' ')} | {row['deliveries']} | {row['positive_episodes']} | {row['deliveries']/256:.4f} |")
        report.extend(["", "## Paired differences", "",
                       "Positive values favor the first condition. Each difference is the mean number of additional requested shelves delivered per 500 steps. "
                       "The descriptive 95% Student intervals use the eight independent training-seed means, with seven degrees of freedom.", "",
                       "| Comparison | Difference | 95% interval | Seeds with positive / zero / negative effects |",
                       "|---|---:|---|---|"])
        for row in findings["effects"]:
            lo,hi = row["ci_low"],row["ci_high"]
            interval = "identical seed effects" if lo is None else f"[{500*lo:.4f}, {500*hi:.4f}]"
            diffs = row["seed_differences"]
            signs = [sum(x>0 for x in diffs),sum(x==0 for x in diffs),sum(x<0 for x in diffs)]
            report.append(f"| {row['live']} minus {row['reference']} | {500*row['mean_difference']:.4f} | {interval} | {' / '.join(map(str,signs))} |")
        report.extend(["","## Peer links and action changes","",
                       "These counts use the states visited in each live condition. Each potential link is one unordered robot pair at one step. "
                       "The action comparison evaluates the same policy twice on the same state, once with the live peer aggregate and once with it set to zero.",""])
        for row in findings["arms"]:
            if row["arm"] in ("clean_live","private_live"):
                report.append(f"- {row['arm'].replace('_',' ')} produced {row['edges']:,} active links across {row['eligible_pairs']:,} possible links. "
                              f"Masking changed {row['same_state_action_changes']:,} of {row['receivers']:,} robot actions.")
        report.extend(["","## Matched no-peer training control",""])
        if e2:
            report.append(f"The clean policy passed the competence check. Eight policies were independently trained with peer aggregation masked. "
                          f"Across 256 matched test episodes, the live-trained policy delivered a mean of {500*e2['mean']:.4f} additional shelves per 500 steps.")
            if all(v is not None for v in e2["ci95"]):
                report.append("The seed-level 95% interval was [{:.4f}, {:.4f}].".format(*(500*v for v in e2["ci95"])))
        elif "competence" in status:
            report.append("The clean/live policy failed the prespecified competence check, which requires at least one delivery and a higher delivery rate than uniform random. The matched no-peer training control was therefore withheld.")
        elif "private edge" in status:
            report.append("At least one private link activated. The prespecified protocol requires an implementation audit before running the matched no-peer training control.")
        report.extend(["","## Reproducibility","",
                       "Training used two NVIDIA A100 40 GB GPUs, with four independent training seeds per GPU. The original frozen model and simulator code were used. "
                       "Evaluation used CPU inference and greedy actions. Private evaluation used the configured episode-level privacy budget of 20. "
                       "The full evidence archive contains checkpoint identities, resolved configurations, GPU and package receipts, per-episode action traces, and arm and seed summaries. "
                       "The primary outcome measures completed deliveries on this one warehouse configuration.",
                       "",f"Archive SHA-256 `{hashlib.sha256(path.read_bytes()).hexdigest()}`",""])
        destination.mkdir(parents=True,exist_ok=True)
        text = "\n".join(report)
        (destination / "RSS_Modal_results.txt").write_text(text,encoding="utf-8")
        for source,target in (("e1/full/arms.csv","arms"),("e1/full/seeds.csv","seeds"),
                              ("e1/full/episodes.csv","episodes"),("e1/full/effects.csv","effects")):
            (destination / f"RSS_Modal_{target}.csv").write_bytes(z.read(source))
    shutil.copyfile(path,destination/"RSS_Modal_full_evidence.zip")
    print(text)


if __name__ == "__main__":
    publish(Path(sys.argv[1]),Path(sys.argv[2]))
