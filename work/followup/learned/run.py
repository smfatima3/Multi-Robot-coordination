"""Learn one-bit route decisions from scout observations, then evaluate RWARE deliveries."""
import argparse
import csv
import hashlib
import itertools
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "protocol.json").read_text())
LAYERS = ("global", "zone", "individual")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_out(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Dispatch(nn.Module):
    def __init__(self, features, mode):
        super().__init__()
        self.mode = mode
        self.sender = nn.Sequential(nn.Linear(28,32),nn.Tanh(),nn.Linear(32,4),nn.Tanh())
        self.receiver = nn.Sequential(nn.Linear(33,32),nn.Tanh(),nn.Linear(32,2))
        center = features.mean(0)
        scale = features.std(0, unbiased=False)
        self.register_buffer("center", center)
        self.register_buffer("scale", torch.where(scale>1e-6, scale, torch.ones_like(scale)))

    def message(self, features):
        x = (features - self.center[1]) / self.scale[1]
        if self.mode == "individual_only":
            x = torch.cat([torch.zeros_like(x[:,:20]),x[:,20:]],dim=1)
        return self.sender(x)

    def logits(self, courier, message, present):
        x = (courier-self.center[0]) / self.scale[0]
        return self.receiver(torch.cat([x,message*present,present],dim=1))


def states(distances, probe, contexts, grid_shape):
    records = {}
    fac = SPEC["factorial"]
    for d, side, heading, request in itertools.product(distances,fac["scout_sides"],fac["headings"],fac["requested_sides"]):
        s = probe.Scenario(d,side,heading,request,0,0)
        env, obs = probe.warehouse(s)
        try:
            assert probe.sensed_request(obs[0],s.bays) is None
            assert probe.sensed_request(obs[1],s.bays) == request
            c = contexts(obs,0.0,grid_shape(env))
            x = torch.from_numpy(np.concatenate([c[l] for l in LAYERS],axis=-1))
        finally:
            env.close()
        records[d,side,heading,request] = x
        if request == 1:
            left = records[d,side,heading,0]
            assert torch.equal(x[0],left[0]) and torch.equal(x[1,20:],left[1,20:])
            assert not torch.equal(x[1,:20],left[1,:20])
    return records


def fit(features, labels, seed, mode):
    spec = SPEC["training"]
    torch.manual_seed(seed)
    model = Dispatch(features,mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"],weight_decay=spec["weight_decay"])
    sampler = torch.Generator().manual_seed(seed+100000)
    for _ in range(spec["updates"]):
        batch = torch.randint(len(labels),(spec["batch_size"],),generator=sampler)
        keep = (torch.rand(spec["batch_size"],1,generator=sampler)>=spec["dropout_probability"]).float()
        data = features[batch]
        scores = model.logits(data[:,0], model.message(data[:,1]), keep)
        loss = nn.functional.cross_entropy(scores, labels[batch])
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss for {mode}/{seed}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        clean = model.logits(features[:,0],model.message(features[:,1]),torch.ones(len(labels),1))
        accuracy = float((clean.argmax(1)==labels).double().mean())
    return model, accuracy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--v8", type=Path, default=HERE.parents[1]/"v8/icra_paper1_experiments")
    p.add_argument("--two-bay", type=Path, default=HERE.parent/"two_bay")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    sys.path[:0] = [str(args.two_bay),str(args.v8/"src")]
    import run_probe as probe
    from icra_privacy.contexts import extract_contexts
    from icra_privacy.env import grid_shape
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    ckpts = out/"checkpoints"
    ckpts.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = states(SPEC["training_distances"],probe,extract_contexts,grid_shape)
    x = torch.stack(list(train.values()))
    y = torch.tensor([k[-1] for k in train])
    models = {}
    training = []
    for seed, mode in itertools.product(SPEC["training_seeds"],SPEC["models"]):
        model, acc = fit(x,y,seed,mode)
        models[seed,mode] = model
        path = ckpts/f"{seed}_{mode}.pt"
        torch.save({"state":model.state_dict(),"mode":mode,"seed":seed,"protocol_sha256":digest(HERE/"protocol.json")},path)
        training.append({"seed":seed,"mode":mode,"n_parameters":sum(p.numel() for p in model.parameters()),
                         "clean_training_accuracy":acc,"checkpoint_sha256":digest(path)})
    assert len({r["n_parameters"] for r in training})==1
    assert set(SPEC["training_distances"]).isdisjoint(SPEC["test_distances"])
    test = states(SPEC["test_distances"],probe,extract_contexts,grid_shape)
    potential = {}
    for (d,side,heading,request), chosen in itertools.product(test, [0,1]):
        scenario = probe.Scenario(d,side,heading,request,0,chosen)
        # "independent" in the underlying controller accepts an externally supplied
        # dispatch decision; the intervention for model inference is recorded below.
        outcome = probe.run(scenario,"hidden","independent")
        assert outcome["first_target"]==chosen
        potential[d,side,heading,request,chosen] = outcome
    predictions = []
    summaries = []
    for (seed,mode),model in models.items():
        for channel in SPEC["interventions"]:
            group = []
            for key, donor in itertools.product(test,SPEC["factorial"]["independent_donor_requested_sides"]):
                d, side, heading, request=key
                sender_request = donor if channel=="independent" else request
                receiver = test[key][0:1]
                sender = test[d,side,heading,sender_request][1:2]
                with torch.inference_mode():
                    present = torch.full((1,1), float(channel!="masked"))
                    scores = model.logits(receiver,model.message(sender),present)
                    choice = int(scores.argmax(-1).item())
                row = potential[*key,choice]
                result = dict(seed=seed,model=mode,channel=channel,distance=d,scout_side=side,
                              heading=heading,request=request,independent_donor=donor,
                              actual_donor="" if channel=="masked" else sender_request,
                              target=choice,correct=int(choice==request),logit_left=float(scores[0,0]),logit_right=float(scores[0,1]),
                              time=row["restricted_time"],on_time=row["on_time"],delivered=row["delivered"])
                predictions.append(result)
                group.append(result)
            means={k:sum(r[k] for r in group)/len(group) for k in ("correct","time","on_time","delivered")}
            summaries.append(dict(seed=seed,model=mode,channel=channel,n_cells=len(group),**means))
    csv_out(out/"training.csv",training)
    csv_out(out/"predictions.csv",predictions)
    csv_out(out/"simulator_trajectories.csv",list(potential.values()))
    csv_out(out/"seed_results.csv",summaries)
    blocks=[]
    for mode in SPEC["models"]:
        lookup = {(r["seed"],r["channel"]):r for r in summaries if r["model"]==mode}
        for seed in SPEC["training_seeds"]:
            live,masked,ind = (lookup[seed,k] for k in SPEC["interventions"])
            blocks.append(dict(seed=seed,model=mode,live_accuracy=live["correct"],masked_accuracy=masked["correct"],
                               independent_accuracy=ind["correct"],live_steps=live["time"],masked_minus_live_steps=masked["time"]-live["time"],
                               independent_minus_live_steps=ind["time"]-live["time"],live_on_time=live["on_time"],masked_on_time=masked["on_time"]))
    summary = dict(train_combinations=len(train),test_combinations=len(test),unique_real_rollouts=len(potential),predicted_cells=len(predictions),
                   parameter_count=training[0]["n_parameters"],rows=blocks,protocol_sha256=digest(HERE/"protocol.json"),
                   source_sha256=digest(Path(__file__)),two_bay_protocol_sha256=digest(args.two_bay/"protocol.json"),
                   two_bay_source_sha256=digest(args.two_bay/"run_probe.py"),v8_contexts_sha256=digest(args.v8/"src/icra_privacy/contexts.py"),
                   versions={k:version(k) for k in ["torch","numpy","gymnasium","rware"]},
                   scope="Supervised target choice with one noiseless forced sender-to-receiver link, scripted feedback navigation and stationary scout. No end-to-end learned message/navigation or privacy claim. The centroid decision is binary; forecasts are evaluated via 48 feasible matched potential dispatch rollouts on fresh half-distances.")
    (out/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(blocks,indent=2))


if __name__=="__main__":
    main()
