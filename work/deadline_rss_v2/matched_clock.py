"""Measure the clock correction on exactly the previous deployment starts and model."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from gates import admit
from runner import HERE, result
from sim import simulate


def main():
    old = HERE.parent / "deadline_rss"
    model = json.loads((old / "model.json").read_bytes())
    totals = defaultdict(Counter)
    changes = []
    for path in sorted((old / "traces" / "e2").glob("*.json.gz")):
        arms = json.loads(gzip.decompress(path.read_bytes()))["arms"]
        for name in ("proposed","all","local","masked"):
            ep = arms[name]
            changed = []
            for row in ep["slots"]:
                t = row["t"]
                # v1 saves action indices. An event at index t occurs after the choice at t.
                outstanding = [j for j in ep["jobs"] if j["owner"]==row["i"] and j["release"]<=t<j["due"]
                               and (j["completion"]<0 or j["completion"]>=t)]
                focal = min(outstanding,key=lambda j:(j["due"],j["id"]),default=None)
                features = dict(row,focal=focal["id"] if focal else -1,slack=focal["due"]-t if focal else -1)
                if admit(name,features,model,ep["seed"],t,row["i"]) != row["admit"] and row["available"]:
                    changed.append(t)
            if changed:
                run = simulate(ep["seed"],ep["layout"],ep["load"],ep["controller"],name,model)
                assert ep["workload_hash"]==run["workload_hash"] and ep["initial"]==run["initial"]
                first=min(changed)
                assert ep["actions"][:8*first] == run["actions"][:8*first]
                stats=result(run)
                changes.append(dict(seed=ep["seed"],arm=name,first_changed_admission=first,
                                    different_actions=ep["actions"]!=run["actions"]))
            else:
                # With identical effective receiver inputs, every action remains identical
                # by induction. Independently score the archived stock events at t+1.
                due=[j for j in ep["jobs"] if j["due"]<=500]
                stats=dict(due=len(due),on=sum(0<=j["completion"]<j["due"] for j in due),volume=len(ep["events"]))
            totals[name].update({k:stats[k] for k in ("on","due","volume")})
            totals[name]["starts"]+=1
    assert all(v["starts"]==128 for v in totals.values())
    (HERE/"matched_clock.json").write_text(json.dumps(dict(totals=totals,effective_gate_changes=changes),indent=2)+"\n")
    print(dict(totals),"forward replays",len(changes))


if __name__=="__main__":
    main()
