"""Frozen two-bay dispatch under three fixed allocations, evaluated at one decision."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
LEARNED = WORK / "followup/learned"
TWO_BAY = WORK / "followup/two_bay"
V8 = WORK / "v8/icra_paper1_experiments/src"
sys.path[:0] = [str(LEARNED), str(TWO_BAY), str(V8)]
import run as dispatch
import run_probe as navigation
from icra_privacy.contexts import extract_contexts
from icra_privacy.env import grid_shape
from icra_privacy.privacy import l2_clip, per_release_rho_from_window_epsilon, privacy_report


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    protocol = json.loads((HERE / "protocol.json").read_text())
    trials = protocol["draws_per_twin_pair"]
    cases = dispatch.states(dispatch.SPEC["test_distances"], navigation, extract_contexts, grid_shape)
    assert len(cases) == 24
    training = read_csv(LEARNED / "training.csv")
    paths = {}
    for row in read_csv(LEARNED / "simulator_trajectories.csv"):
        key = (int(row["distance"]), int(row["scout_side"]), row["heading"], int(row["request"]), int(row["first_target"]))
        assert key not in paths and row["delivered"] == "1"
        paths[key] = int(row["restricted_time"])
    assert len(paths) == 48
    rho = per_release_rho_from_window_epsilon(20, 1e-5, 500)
    caps = dict.fromkeys(dispatch.LAYERS, 1.)
    accounts = {}
    for name, values in protocol["fractions"].items():
        acct = privacy_report(rho, dict(zip(dispatch.LAYERS,values,strict=True)), caps, 1e-5, 500)
        assert math.isclose(acct.epsilon_window,20) and math.isclose(sum(acct.layer_rhos.values()),rho)
        accounts[name] = acct
    rows = []
    for model_id, row in enumerate(training):
        seed, mode = int(row["seed"]), row["mode"]
        path = LEARNED / "checkpoints" / f"{seed}_{mode}.pt"
        assert sha(path) == row["checkpoint_sha256"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["seed"] == seed and checkpoint["mode"] == mode
        assert checkpoint["protocol_sha256"] == sha(LEARNED/"protocol.json")
        model = dispatch.Dispatch(torch.stack(list(cases.values())), mode)
        model.load_state_dict(checkpoint["state"], strict=True)
        model.eval()
        inputs = torch.stack(list(cases.values()))
        messages = l2_clip(model.message(inputs[:,1]),1.)
        totals = {name:[0,0,0] for name in ["clipped_clean",*accounts]}
        for i,key in enumerate(cases):
            distance, side, heading, request = key
            geometry = (distance*2+side)*2+int(heading=="DOWN")
            generator = torch.Generator().manual_seed(protocol["noise_seed"] + 1000*seed + geometry)
            noise = torch.randn((trials,4),generator=generator)
            twin_index = list(cases).index((distance,side,heading,1-request))
            assert torch.equal(inputs[i,0],inputs[twin_index,0])
            if mode == "individual_only":
                assert torch.equal(messages[i],messages[twin_index])
            for name, result in totals.items():
                sigma = accounts[name].layer_sigmas["individual"] if name in accounts else 0.
                choices = model.logits(inputs[i,0].expand(trials,-1),messages[i]+sigma*noise,torch.ones(trials,1)).argmax(1)
                right = int(choices.sum())
                correct = right if request==1 else trials-right
                steps = (trials-right)*paths[(*key,0)] + right*paths[(*key,1)]
                result[0] += correct
                result[1] += steps
                result[2] += trials
        for name,(correct,steps,count) in totals.items():
            if mode == "individual_only":
                assert 2*correct == count
            rows.append(dict(seed=seed,model=mode,allocation=name,correct=correct,decisions=count,
                             accuracy=correct/count,mean_steps=steps/count))
    write_rows(HERE/"seed_results.csv",rows)
    summaries = []
    for mode in dispatch.SPEC["models"]:
        for name in ["clipped_clean",*accounts]:
            group = [r for r in rows if r["model"]==mode and r["allocation"]==name]
            assert len(group)==5
            summaries.append(dict(model=mode,allocation=name,accuracy=sum(r["accuracy"] for r in group)/5,
                                  mean_steps=sum(r["mean_steps"] for r in group)/5))
    sources = [LEARNED/"protocol.json",LEARNED/"run.py",LEARNED/"training.csv",LEARNED/"simulator_trajectories.csv",
               TWO_BAY/"run_probe.py",V8/"icra_privacy/privacy.py",HERE/"protocol.json",Path(__file__)]
    report = dict(summary=summaries, rho_per_release=rho, accounts={k:a.as_dict() for k,a in accounts.items()},
                  balanced_binary_best_possible_accuracy_single_clipped_message={
                      name:float(ndtr(1/a.layer_sigmas["individual"])) for name,a in accounts.items()},
                  source_sha256={str(p.relative_to(WORK)):sha(p) for p in sources},torch=torch.__version__)
    (HERE/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summaries,indent=2))


if __name__ == "__main__":
    main()
