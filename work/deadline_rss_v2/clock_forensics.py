"""Isolate the clock error on the original saved trajectories, without refitting."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "deadline_rss"


def main():
    sys.path.insert(0, str(OLD))
    from sim import simulate
    from runner import binary
    model = json.loads((OLD / "model.json").read_bytes())
    totals = defaultdict(Counter)
    fork_stats = Counter()
    replays = []
    for split in ("train", "validation", "competence", "e1", "e2", "e3"):
        checked = set()
        for path in sorted((OLD / "runs" / split).glob("*.json")):
            receipt = json.loads(path.read_bytes())
            packed = (OLD / "traces" / split / (path.stem + ".json.gz")).read_bytes()
            assert sha256(packed).hexdigest() == receipt["evidence_sha256"]
            evidence = json.loads(gzip.decompress(packed))
            for arm, ep in evidence["arms"].items():
                stats = totals["/".join([split, ep["layout"], ep["controller"], arm])]
                jobs = ep["jobs"]
                native = {order: (index, shelf) for index, order, shelf in ep["events"]}
                assert len(native) == len(ep["events"])
                assert all(native.get(j["id"],(-1, j["shelf"])) == (j["completion"],j["shelf"]) for j in jobs)
                # Events in v1 mark the index of the action, at the end of which a completion occurred.
                orig_due = [j for j in jobs if j["due"] < 500]
                orig_on = sum(0 <= j["completion"] <= j["due"] for j in orig_due)
                assert (orig_on,len(orig_due),len(native)) == tuple(receipt["arms"][arm][k] for k in ("on","due","volume"))
                observed = [j for j in jobs if j["due"] <= 500]
                corrected_on = sum(j["completion"] >= 0 and j["completion"] + 1 <= j["due"] for j in observed)
                lost = sum(j["completion"] == j["due"] for j in orig_due)
                last = [j for j in jobs if j["due"] == 500]
                end_on = sum(j["completion"] >= 0 for j in last)
                assert corrected_on == orig_on - lost + end_on
                stats.update(starts=1,old_on=orig_on,old_due=len(orig_due),fixed_on=corrected_on,
                             fixed_due=len(observed),late_by_one=lost,at_horizon=len(last),
                             on_at_horizon=end_on,deliveries=len(native))
            if split == "e1":
                for row in receipt["decisions"]:
                    fork_stats["original_focal_opportunities"] += 1
                    fork_stats["expired_at_read"] += row["slack"] == 0
                    base = evidence["arms"]["masked"]
                    opened = evidence["forks"].get(f"{row['t']}-{row['i']}",base)
                    jobs = [next(j for j in ep["jobs"] if j["id"] == row["focal"]) for ep in (base,opened)]
                    y0,y1 = [int(0 <= j["completion"] < j["due"]) for j in jobs]
                    fork_stats["old_focal_effect_label_changed"] += y1-y0 != row["effect"]
            if split in ("e1","e2","e3"):
                cell = receipt["layout"], receipt["controller"], receipt["load"]
                if cell not in checked:
                    arm = "masked" if split == "e1" else "proposed"
                    old = evidence["arms"][arm]
                    replay = simulate(old["seed"],old["layout"],old["load"],old["controller"],arm,model)
                    assert binary(replay) == binary(old)
                    checked.add(cell)
                    replays.append(dict(split=split,seed=old["seed"],arm=arm,action_sha256=old["actions_hash"]))
    out = dict(description="Original evidence with fixed actions, original focal tickets and model. "
               "These rescored counts isolate endpoint arithmetic and are not the corrected live intervention.",
               original_reproductions=replays,e1_original_focal=dict(fork_stats),cells=totals)
    (HERE/"clock_forensics.json").write_text(json.dumps(out,indent=2)+"\n")
    print("Old proposed deployment",totals["e2/original/original/proposed"])
    print("Old accept-all deployment",totals["e2/original/original/all"])
    print("Original E1",dict(fork_stats),"full reproductions",len(replays))


if __name__ == "__main__":
    main()
