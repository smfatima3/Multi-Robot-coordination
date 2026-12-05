"""Fill the missing pilot arm and evaluate a frozen ownership-by-message comparison."""
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE / "ownership_protocol.json").read_bytes())
OUT = HERE / "ownership"
PILOT = ROOT / "outputs/RSS_four_robot_dispatch_pilot_evidence.zip"
NOTEBOOK = ROOT / "outputs/RSS_four_robot_dispatch_pilot.ipynb"
SOURCE = {"assigned_live": "dense_clean", "assigned_masked": "masked", "unrestricted_masked": "unrestricted_local"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_controller():
    assert sha(NOTEBOOK.read_bytes()) == SPEC["source_notebook_sha256"]
    code = "".join(json.loads(NOTEBOOK.read_bytes())["cells"][1]["source"])
    definitions = code[code.index('"""Paired RWARE'):code.index("def pilot(out):")]
    ns = {}
    exec(compile(definitions, str(NOTEBOOK), "exec"), ns)
    pilot_robot = ns["Robot"]

    class UnrestrictedReceiver(pilot_robot):
        def decide(self, obs, view, occupied, peer_locations, arm, t):
            return super().decide(obs, view, occupied, peer_locations, "unrestricted_local", t)

    return ns, pilot_robot, UnrestrictedReceiver


def main():
    assert __debug__
    with zipfile.ZipFile(PILOT) as z:
        assert z.testzip() is None
        receipt = z.read("results.json")
        assert sha(receipt) == SPEC["fitted_receipt_sha256"]
        previous = list(csv.DictReader(io.StringIO(z.read("heldout.csv").decode())))
    ns, assigned, unrestricted = load_controller()
    dispatch = ns["Dispatch"](False)
    dispatch.counts[:] = json.loads(receipt)["training_counts"]
    pilot_index = {(int(row["seed"]), row["arm"]): row for row in previous}
    OUT.mkdir(exist_ok=True)
    groups = {}
    for group, field in [("pilot_addendum", "pilot_addendum_seeds"), ("fresh", "fresh_seeds")]:
        low, high = SPEC[field]
        seeds = list(range(low, high+1))
        rows = []
        for seed in seeds:
            one = {}
            for arm in SPEC["arms"]:
                if group == "pilot_addendum" and arm in SOURCE:
                    row = dict(pilot_index[seed, SOURCE[arm]])
                else:
                    dest = OUT / f"{seed}-{arm}.npz"
                    if not dest.exists():
                        ns["Robot"] = unrestricted if arm == "unrestricted_live" else assigned
                        radio = "dense_clean" if arm == "unrestricted_live" else SOURCE[arm]
                        row, actions, events = ns["run_episode"](seed, radio, dispatch)
                        row.update(arm=arm, design=sha((HERE/"ownership_protocol.json").read_bytes()))
                        temporary = dest.with_suffix(".tmp.npz")
                        np.savez_compressed(temporary, row=json.dumps(row), actions=actions, events=events)
                        temporary.replace(dest)
                    with np.load(dest, allow_pickle=False) as data:
                        row = json.loads(str(data["row"]))
                        assert (row["seed"], row["arm"]) == (seed, arm)
                        assert row["design"] == sha((HERE/"ownership_protocol.json").read_bytes())
                        assert data["actions"].shape == (500, 4) and data["events"].shape == (500,)
                        assert all(sha(data[key].tobytes()) == row[key+"_sha256"] for key in ("actions", "events"))
                        assert data["events"].sum() == row["deliveries"]
                one[arm] = row
            assert len({row["initial"] for row in one.values()}) == 1
            rows.append([int(one[arm]["deliveries"]) for arm in SPEC["arms"]])
            if (seed-low+1)%6 == 0:
                print(group, seed-low+1, "of",len(seeds), flush=True)
        values = np.array(rows)
        resample = np.random.default_rng(254197).integers(len(seeds), size=(20000,len(seeds)))
        fixed_delta = values[:,0]-values[:,1]
        free_delta = values[:,2]-values[:,3]
        contrasts = {}
        for name, delta in [("assigned_live_minus_masked",fixed_delta),("unrestricted_live_minus_masked",free_delta),
                            ("assigned_minus_unrestricted_effect",fixed_delta-free_delta)]:
            contrasts[name] = {"mean":float(delta.mean()), "ci95":np.quantile(delta[resample].mean(axis=1), [.025,.975]).tolist(),
                               "seed_differences":delta.tolist()}
        groups[group] = {"seeds":seeds, "deliveries":rows, "arm_totals":dict(zip(SPEC["arms"],values.sum(axis=0).tolist())),
                         "contrasts":contrasts}
    result = {"groups":groups,"protocol":SPEC,"python":sys.version,"versions":{p:ns["version"](p) for p in ("rware","gymnasium","networkx","numpy")}}
    (OUT/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    for name, group in groups.items():
        print(name,group["arm_totals"],[(k,v["mean"],v["ci95"]) for k,v in group["contrasts"].items()])


if __name__ == "__main__":
    main()
