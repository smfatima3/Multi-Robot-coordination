import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.inference_mode()
def replay(seed_dir, diagnostic, output):
    from evaluate_peers import initial_hash, queue_ids, shuffled_group
    from icra_privacy.contexts import LAYER_NAMES, extract_contexts
    from icra_privacy.env import grid_shape, make_rware_env, reset_env, step_env
    from icra_privacy.model import HierarchicalActorCritic, alignment_weights_tensor

    run = seed_dir / "evaluation"
    verified = read_json(run / "verified.json")
    config_path = seed_dir / "train/config.yaml"
    ckpt = seed_dir / "train/checkpoint.pt"
    trace_file = run / "clean_live.npz"
    trace_info = read_json(run / "clean_live.json")
    train_seed = int(seed_dir.name)
    identity = read_json(seed_dir / "checkpoint_identity.json")
    assert identity == verified["checkpoint"] and identity["seed"] == train_seed
    assert digest(ckpt) == identity["checkpoint_sha256"]
    assert digest(config_path) == identity["config_sha256"]
    assert digest(trace_file) == trace_info["trace_sha256"]
    assert digest(diagnostic / "evaluate_peers.py") == verified["eval_script_sha256"]
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload = torch.load(ckpt, map_location="cpu",weights_only=True)
    meta = payload["extra"]
    assert meta["seed"] == train_seed and meta["global_environment_steps"] == verified["train_steps"]
    model = HierarchicalActorCritic(meta["context_dims"],meta["n_actions"],cfg).eval()
    model.load_state_dict(payload["model_state"],strict=True)
    agents = meta["n_agents"]
    with np.load(trace_file,allow_pickle=False) as archive:
        trace = {k:archive[k] for k in archive.files}
    ids = trace["episode_ids"].tolist()
    horizon = cfg["environment"]["max_steps"]
    assert (len(ids),horizon,agents,meta["n_actions"]) == (8,500,4,5)
    assert ids == [r["episode_seed"] for r in trace_info["episodes"]]
    envs = [make_rware_env(cfg) for _ in ids]
    obs = [reset_env(e,s) for e,s in zip(envs,ids)]
    assert [initial_hash(e) for e in envs] == [r["initial_state_sha256"] for r in trace_info["episodes"]]
    weights = alignment_weights_tensor(cfg,len(ids),torch.device("cpu"))
    shapes = [grid_shape(e) for e in envs]
    offsets = torch.from_numpy(np.stack([np.random.default_rng(s+40000000).integers(1,agents-1,(horizon,agents)) for s in ids],axis=1))
    pair_i,pair_j = torch.triu_indices(agents,agents,offset=1)
    snapshot = []
    def get_input(_module, args):
        snapshot.append(args[0])
    hook = model.actor.register_forward_pre_hook(get_input)
    logits = {label:np.empty((horizon,len(ids),agents,meta["n_actions"]),np.float32) for label in ("live","masked","shuffled")}
    degree = np.empty((horizon,len(ids),agents),np.uint8)
    try:
        for t in range(horizon):
            ctx = [extract_contexts(o,t/horizon,shape) for o,shape in zip(obs,shapes)]
            inputs = {name:torch.from_numpy(np.stack([c[name] for c in ctx])) for name in LAYER_NAMES}
            result = model(inputs,weights,verified["accountant"]["total_rho_per_release"],False,weights)
            original = snapshot.pop()
            self_features,group = original.split([3*model.embedding_dim,model.embedding_dim],dim=-1)
            mask = result["group_mask"]
            assert np.array_equal(mask[:,pair_i,pair_j].numpy(),trace["live_graph"][t])
            assert np.array_equal(group.ne(0).any(-1).numpy(),trace["nonzero_group"][t])
            degree[t] = mask.sum(-1).numpy()
            shuffled = shuffled_group(result["messages"][model.group_feature_layer],mask,offsets[t])
            alternatives = {"live":result["logits"]}
            for label,group_input in (("masked",torch.zeros_like(group)),("shuffled",shuffled)):
                alternatives[label] = model.actor(torch.cat([self_features,group_input],dim=-1))
                snapshot.pop()
            for label,z in alternatives.items():
                assert torch.isfinite(z).all()
                assert np.array_equal(z.argmax(-1).numpy(),trace["action_"+label][t])
                logits[label][t] = z.numpy()
            for i,env in enumerate(envs):
                before = queue_ids(env)
                obs[i],rewards,done,_ = step_env(env,trace["action"][t,i].tolist())
                events = sum(a!=b for a,b in zip(before,queue_ids(env),strict=True))
                assert rewards == [float(events)]*agents and events == trace["deliveries"][t,i] and done == (t==horizon-1)
    finally:
        hook.remove()
        for env in envs:
            env.close()
    probabilities = {k:torch.from_numpy(z).double().softmax(-1).numpy() for k,z in logits.items()}
    output_file = output / f"seed_{train_seed}_probabilities.npz"
    np.savez_compressed(output_file,episode_ids=np.asarray(ids),degree=degree,**probabilities)
    rows=[]
    for label in ("masked","shuffled"):
        p,q=probabilities["live"],probabilities[label]
        tv=np.abs(p-q).sum(-1)/2
        differences=(p.argmax(-1)!=q.argmax(-1))
        assert np.max(tv[degree==0],initial=0)==0
        for stratum,selector in (("all",np.full(tv.shape,True)),("empty",degree==0),("nonempty",degree>0),("partial",(degree>0)&(degree<agents-1)),("full",degree==agents-1)):
            values=tv[selector]
            row=dict(training_seed=train_seed,alternative=label,stratum=stratum,
                     decision_count=values.size,tv_sum=float(values.sum()),
                     argmax_changes=int(differences[selector].sum()))
            if values.size:
                row.update(tv_mean=float(values.mean()),tv_p50=float(np.median(values)),
                           tv_p95=float(np.quantile(values,.95)),tv_max=float(values.max()))
            rows.append(row)
    return rows,dict(training_seed=train_seed,episode_seeds=ids,checkpoint_sha256=digest(ckpt),
                     config_sha256=digest(config_path),trace_sha256=digest(trace_file),probabilities_sha256=digest(output_file))


def main():
    parser=argparse.ArgumentParser()
    for key in ("v8","diagnostic","pilot","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    sys.path[:0]=[str(args.diagnostic.resolve()),str((args.v8/"src").resolve())]
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    rows=[]
    identities=[]
    for train_seed in (6101,6102,6103):
        r,record = replay(args.pilot/str(train_seed),args.diagnostic,args.output)
        rows.extend(r)
        identities.append(record)
    with (args.output/"seed_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    metadata = dict(runtime={k:importlib.metadata.version(k) for k in ("rware","gymnasium","numpy","torch","PyYAML")},
                    torch_build=torch.__version__,python=sys.version,platform=platform.platform(),
                    model_source_sha256=digest(args.v8/"src/icra_privacy/model.py"),
                    audit_script_sha256=digest(Path(__file__)),seeds=identities)
    (args.output/"provenance.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    for r in rows:
        if r["stratum"]=="all":
            print(r,flush=True)


if __name__=="__main__":
    main()
