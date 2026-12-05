"""Cross receiver admission and payload on paired, event-verified two-bay dispatches."""
import csv
import hashlib
import io
import itertools
import json
import math
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.special import ndtr
from scipy.stats import sem, t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "work/v8/icra_paper1_experiments/src"
TWO = ROOT / "work/followup/two_bay"
sys.path[:0] = [str(SRC),str(TWO)]
import run_probe as nav
from icra_privacy.contexts import extract_contexts, LAYER_NAMES
from icra_privacy.env import grid_shape
from icra_privacy.model import HierarchicalActorCritic
from icra_privacy.privacy import per_release_rho_from_window_epsilon,privacy_report


SPEC = json.loads((HERE/"protocol.json").read_text())
PAYLOADS = ("individual","global")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_out(name, rows):
    with (HERE / name).open("w", newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def states(distances):
    keys = list(itertools.product(distances,SPEC["public_scout_sides"],SPEC["carrier_headings"],SPEC["requests"]))
    tensors = {k:[] for k in LAYER_NAMES}
    twins = {}
    for d,s,h,r in keys:
        env, obs = nav.warehouse(nav.Scenario(d,s,h,r,0,0))
        try:
            assert nav.sensed_request(obs[0],((1,2),(1+2*d,2))) is None
            assert nav.sensed_request(obs[1],((1,2),(1+2*d,2))) == r
            previous = twins.setdefault((d,s,h),nav.native_hash(obs[0]))
            assert previous == nav.native_hash(obs[0])
            ctx = extract_contexts(obs,0.,grid_shape(env))
            for k in LAYER_NAMES:
                tensors[k].append(ctx[k])
        finally:
            env.close()
    tensors = {k:torch.as_tensor(np.stack(v)) for k,v in tensors.items()}
    assert torch.equal(tensors["individual"][::2,1],tensors["individual"][1::2,1])
    assert (tensors["global"][::2,1]!=tensors["global"][1::2,1]).any(-1).all()
    return keys,tensors


def physically_measure(keys):
    times = np.empty((len(keys),2))
    ontime = np.empty_like(times)
    rows = []
    for i,(distance,side,heading,request) in enumerate(keys):
        for initial in (0,1):
            row = nav.run(nav.Scenario(distance,side,heading,request,0,initial),"hidden","independent")
            assert row["delivered"] and row["first_target"]==initial
            assert row["restricted_time"]==row["delivery_time"]==len(row["actions"].split())
            times[i,initial] = row["delivery_time"]
            ontime[i,initial] = row["on_time"]
            rows.append(row)
    csv_out("simulator_trajectories.csv",rows)
    return times,ontime


def templates(keys,encoded,test_keys):
    output = {}
    for layer in PAYLOADS:
        directions = []
        centers = []
        for side in (0,1):
            means = []
            for bit in (0,1):
                select = [i for i,k in enumerate(keys) if k[1]==side and k[-1]==bit]
                means.append(encoded[layer][select,1].double().mean(0))
            raw = means[1]-means[0]
            norm = raw.norm().item()
            if layer=="individual":
                assert norm==0
            else:
                assert norm>0
            directions.append(raw/norm if norm>0 else raw)
            centers.append((means[0]+means[1])/2)
        indices = [k[1] for k in test_keys]
        output[layer]=(torch.stack(directions)[indices],torch.stack(centers)[indices])
    return output


def expected(p_right, truths, times, ontime):
    correct = np.where(truths==1,p_right,1-p_right)
    mean = lambda x:float(np.mean(x))
    return dict(accuracy=mean(correct),steps=mean((1-p_right)*times[:,0]+p_right*times[:,1]),
                on_time=mean((1-p_right)*ontime[:,0]+p_right*ontime[:,1]))


def distribution(keys,clipped,models,sigma,times,ontime):
    exact = {}
    truths = np.array([k[-1] for k in keys])
    for layer in PAYLOADS:
        a,b = models[layer]
        score = ((clipped[layer][:,1].double()-b)*a).sum(-1).numpy()
        p = np.zeros(len(keys))
        active = a.norm(dim=1).numpy()>0
        if sigma:
            p[active] = ndtr(score[active]/sigma)
        else:
            p[active] = score[active]>0
        exact[layer]=expected(p,truths,times,ontime)
    return exact


def one_block(model, cfg, keys, clipped, models, times, ontime, seed, block, W):
    private = W>0
    draws = SPEC["draws_per_block"] if private else 1
    n = len(keys)
    assert all(keys[i][:-1]==keys[i+1][:-1] for i in range(0,n,2))
    fractions = torch.full((draws*n,3),1/3)
    rho = per_release_rho_from_window_epsilon(SPEC["eps"],SPEC["delta"],max(1,W))
    gen = torch.Generator().manual_seed(SPEC["random_seed"]+seed*1000+block)
    noises = {k:torch.randn(draws,n//2,2,32,generator=gen).repeat_interleave(2,dim=1).reshape(-1,2,32)
              for k in LAYER_NAMES} if private else None
    msg = model.privatize_messages({k:v.repeat(draws,1,1) for k,v in clipped.items()},
                                    noises,fractions,rho,private)
    _, mask = model.alignment(msg, torch.tensor([cfg["model"]["alignment_weights"][k] for k in LAYER_NAMES]))
    edges = mask[:,0,1].view(draws,n)
    assert torch.equal(edges,mask[:,1,0].view(draws,n))
    truth = np.array([k[-1] for k in keys])
    outcomes = []
    for layer in PAYLOADS:
        a,b = models[layer]
        signed = ((msg[layer][:,1].view(draws,n,32).double()-b)*a).sum(-1)
        target = signed>0
        for gate in ("original","open"):
            active = edges if gate=="original" else torch.ones_like(edges)
            chosen = target & active
            counts = chosen.sum(dim=0).numpy()
            metrics = expected(counts/draws,truth,times,ontime)
            outcomes.append(dict(seed=seed,W=W,block=block,payload=layer,gate=gate,
                                 links=int(active.sum()),opportunities=active.numel(),**metrics))
    return outcomes


def interval(x):
    arr = np.asarray(x)
    if len(arr)<2:
        return None
    radius = float(t.ppf(.975,len(arr)-1)*sem(arr))
    return [float(arr.mean()-radius),float(arr.mean()+radius)]


@torch.inference_mode()
def main():
    assert __debug__
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    dev,train_x = states(SPEC["development_distances"])
    keys,test_x = states(SPEC["evaluation_distances"])
    assert set(dev).isdisjoint(keys)
    times,ontime=physically_measure(keys)
    rows,exact_rows,seed_rows=[],[],[]
    checkpoints={}
    mdl_zip=ROOT/"outputs/RSS_Modal_full_evidence.zip"
    v8_zip=ROOT/"work/modal_job/inputs/ICRA_experimentation_v8.zip"
    assert sha(mdl_zip.read_bytes())==SPEC["expected_checkpoint_bundle_sha256"]
    assert sha(v8_zip.read_bytes())==SPEC["expected_v8_zip_sha256"]
    with zipfile.ZipFile(v8_zip) as v8:
        for f in (SRC/"icra_privacy").glob("*.py"):
            assert f.read_bytes()==v8.read("icra_paper1_experiments/src/icra_privacy/"+f.name)
    with zipfile.ZipFile(mdl_zip) as ck:
        for seed in SPEC["checkpoints"]:
            prefix=f"e1/full/{seed}/"
            iden=json.loads(ck.read(prefix+"checkpoint_identity.json"))
            weights=ck.read(prefix+"train/checkpoint.pt")
            config=ck.read(prefix+"train/config.yaml")
            assert sha(weights)==iden["checkpoint_sha256"] and sha(config)==iden["config_sha256"]
            cfg=yaml.safe_load(config)
            assert cfg["model"]["alignment_threshold"]==.9 and cfg["model"]["embedding_dim"]==32
            for k in LAYER_NAMES:
                assert cfg["model"]["message_clip_norms"][k]==1
                assert math.isclose(cfg["privacy"]["allocation_fractions"][k],1/3)
                assert math.isclose(cfg["model"]["alignment_weights"][k],1/3)
            loaded=torch.load(io.BytesIO(weights),map_location="cpu",weights_only=True)
            meta=loaded["extra"]
            assert meta["seed"]==seed and meta["global_environment_steps"]==2002944 and meta["n_agents"]==4
            model=HierarchicalActorCritic(meta["context_dims"],meta["n_actions"],cfg).eval()
            model.load_state_dict(loaded["model_state"],strict=True)
            train_c=model.clipped_messages(model.encode_clean(train_x))
            test_c=model.clipped_messages(model.encode_clean(test_x))
            decoders=templates(dev,train_c,keys)
            checkpoints[str(seed)]=sha(weights)
            for W in (500,1,0):
                rho=per_release_rho_from_window_epsilon(SPEC["eps"],SPEC["delta"],max(1,W))
                acct=privacy_report(rho,cfg["privacy"]["allocation_fractions"],cfg["model"]["message_clip_norms"],
                                    SPEC["delta"],max(1,W))
                assert math.isclose(acct.epsilon_window,SPEC["eps"])
                sigma=acct.layer_sigmas["global"] if W else 0.
                exact=distribution(keys,test_c,decoders,sigma,times,ontime)
                for layer,m in exact.items():
                    exact_rows.append(dict(seed=seed,W=W,payload=layer,gate="open",sigma=sigma,**m))
                blocks=SPEC["blocks"] if W else 1
                run=[]
                for block in range(blocks):
                    run.extend(one_block(model,cfg,keys,test_c,decoders,times,ontime,seed,block,W))
                rows.extend(run)
                for gate,layer in itertools.product(("original","open"),PAYLOADS):
                    arm=[r for r in run if r["payload"]==layer and r["gate"]==gate]
                    met={k:float(np.mean([r[k] for r in arm])) for k in ("steps","accuracy","on_time")}
                    assert all(abs(met[k]-exact[layer][k])<(0.10 if k=="steps" else .007) for k in met) if gate=="open" else True
                    scientific=exact[layer] if gate=="open" else met
                    seed_rows.append(dict(seed=seed,W=W,gate=gate,payload=layer,
                                          accepted=sum(r["links"] for r in arm),attempted=sum(r["opportunities"] for r in arm),
                                          **scientific,mc_steps=met["steps"],mc_accuracy=met["accuracy"]))
            print("Completed seed",seed,flush=True)
    csv_out("blocks.csv",rows)
    csv_out("open_exact.csv",exact_rows)
    csv_out("checkpoints.csv",seed_rows)
    arms=[]
    comparisons=[]
    for W in (500,1,0):
        for gate,layer in itertools.product(("original","open"),PAYLOADS):
            arm=[r for r in seed_rows if (r["W"],r["gate"],r["payload"])==(W,gate,layer)]
            arms.append(dict(W=W,gate=gate,payload=layer,accepted=sum(r["accepted"] for r in arm),
                             attempted=sum(r["attempted"] for r in arm),**{k:np.mean([r[k] for r in arm])
                             for k in ("accuracy","steps","on_time")}))
        for metric,sgn in (("steps",-1),("accuracy",1)):
            delta=[]
            for seed in SPEC["checkpoints"]:
                arms_seed={(r["gate"],r["payload"]):r[metric] for r in seed_rows if r["seed"]==seed and r["W"]==W}
                delta.append(sgn*(arms_seed["open","global"]-arms_seed["open","individual"]-
                                   arms_seed["original","global"]+arms_seed["original","individual"]))
            mcs=[]
            for b in range(SPEC["blocks"] if W else 1):
                rg=[r for r in rows if r["W"]==W and r["block"]==b]
                signs=lambda r:(1 if r["gate"]=="open" else -1)*(1 if r["payload"]=="global" else -1)
                mcs.append(sum(sgn*signs(r)*r[metric] for r in rg)/len(SPEC["checkpoints"]))
            comparisons.append(dict(W=W,metric=metric,positive_means="added benefit from opening gate with shelf payload",
                                    interaction=float(np.mean(delta)),checkpoint_deltas=delta,
                                    descriptive_training_seed_t95=interval(delta),MC_only_mean=float(np.mean(mcs)),
                                    conditional_MC_only_t95=interval(mcs)))
    csv_out("arms.csv",arms)
    report=dict(arms=arms,interactions=comparisons,checkpoint_hashes=checkpoints,
                test_states=len(keys),development_states=len(dev),physical_test_trajectories=2*len(keys),
                code={p.name:sha(p.read_bytes()) for p in (HERE/"protocol.json",Path(__file__),TWO/"run_probe.py",
                                                          TWO/"protocol.json",SRC/"icra_privacy/model.py",SRC/"icra_privacy/privacy.py")
                      if p.name!="protocol.json"},design_hash=sha((HERE/"protocol.json").read_bytes()),two_bay_design_hash=sha((TWO/"protocol.json").read_bytes()),
                environment={k:version(k) for k in ("numpy","torch","scipy","rware","gymnasium","PyYAML")})
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report["arms"],indent=2))


if __name__=="__main__":
    main()
