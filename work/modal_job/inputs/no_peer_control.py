"""One matched no-peer-training seed, for the conditional Colab comparison."""
import argparse
import csv
import hashlib
import json
import math
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import yaml


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    v8_hash="0fa92363f9d5e1713e6f8fcd420956bfd647392fd969fbcdfcedc1e4ad3cbcbc"
    assert digest(args.archive)==v8_hash
    with zipfile.ZipFile(args.archive) as z:
        for n in z.namelist():
            rel=Path(n).relative_to("icra_paper1_experiments")
            if rel.parts[0] in ("src","configs") and not n.endswith("/"):
                assert (args.root/rel).read_bytes()==z.read(n)
    for name, expected in {"evaluate_peers.py":"d67361529cb02b822251387080c61e3e8903c9d0e667009509066cd18414ffe4",
                          "common.py":"477f28b2424e3bb47220f7fb3ab5048caaf811fb317c25c1b684ca4c8ed658bf",
                          "protocol.json":"1aff5f24ef096d06b23702ade479835ae8285d72e2c8679d07a1cf86fc2b15d9"}.items():
        assert digest(args.harness/name)==expected
    sys.path[:0]=[str(args.root/"src"),str(args.harness)]
    from evaluate_peers import evaluate_arm
    from icra_privacy import trainer
    from icra_privacy.config import load_config
    from icra_privacy.model import HierarchicalActorCritic
    from icra_privacy.privacy import per_release_rho_from_window_epsilon,privacy_report
    phase="pilot" if args.smoke else "full"
    reference=args.reference/phase/str(args.seed)
    spec=json.loads((args.harness/"protocol.json").read_text())[phase]
    assert args.seed in spec["training_seeds"]
    ref=json.loads((reference/"evaluation/verified.json").read_text())
    ident=ref["checkpoint"]
    assert ident["seed"]==args.seed and ident["profile"]==phase and ident["v8_archive_sha256"]==v8_hash
    assert ident["checkpoint_sha256"]==digest(reference/"train/checkpoint.pt")
    assert ident["config_sha256"]==digest(reference/"train/config.yaml")
    assert ref["eval_script_sha256"]==digest(args.harness/"evaluate_peers.py")
    assert ref["episodes_per_arm"]==spec["episodes_per_seed"]
    control=json.loads((reference/"evaluation/clean_live.json").read_text())
    assert control["trace_sha256"]==digest(reference/"evaluation/clean_live.npz")
    reference_rows=control["episodes"]
    ids=[r["episode_seed"] for r in reference_rows]
    assert ids==[10000000+1000*args.seed+i for i in range(spec["episodes_per_seed"])]
    assert all(r["checkpoint_sha256"]==ident["checkpoint_sha256"] and r["training_seed"]==args.seed for r in reference_rows)
    assert all(r["arm"]=="clean_live" for r in reference_rows)
    cfg=load_config([args.root/"configs/base.yaml",args.root/"configs/method_clean.yaml"])
    if args.smoke:
        cfg["training"].update(device="cpu",total_environment_steps=2048,deterministic_torch=True,
                               fused_optimizer=False,allow_tf32=False,cpu_threads=1)
        cfg["environment"]["num_envs"]=8
    else:
        assert yaml.safe_load((reference/"train/config.yaml").read_text())==cfg
        assert torch.cuda.is_available(), "CUDA is required for full training"
    run_dir=args.out/("smoke" if args.smoke else "full")/str(args.seed)
    run_dir.mkdir(parents=True,exist_ok=False)
    train_dir=run_dir/"train"
    cfg["method"]["peer_aggregate"]="zero_at_training_and_inference"
    torch.set_num_threads(1)
    forward_counts=[0]
    def zero_peer(messages,mask):
        forward_counts[0]+=1
        return torch.zeros_like(messages)
    with ExitStack() as stack:
        stack.enter_context(patch.object(HierarchicalActorCritic,"group_feature",staticmethod(zero_peer)))
        if args.smoke:
            stack.enter_context(patch.object(trainer,"_device_from_cfg",lambda cfg:torch.device("cpu")))
        ckpt=trainer.train(cfg,args.seed,train_dir)
    assert forward_counts[0]>0
    state=torch.load(ckpt,map_location="cpu",weights_only=True)
    meta=state["extra"]
    block=cfg["training"]["rollout_steps"]*cfg["environment"]["num_envs"]
    expected=math.ceil(cfg["training"]["total_environment_steps"]/block)*block
    assert meta["seed"]==args.seed and meta["global_environment_steps"]==expected
    if not args.smoke:
        assert ref["train_steps"]==expected
    model=HierarchicalActorCritic(meta["context_dims"],meta["n_actions"],cfg).eval()
    model.load_state_dict(state["model_state"],strict=True)
    torch.set_float32_matmul_precision("highest")
    priv=cfg["privacy"]
    rho=per_release_rho_from_window_epsilon(20,priv["delta"],priv["window_releases"])
    accountant=privacy_report(rho,priv["allocation_fractions"],cfg["model"]["message_clip_norms"],priv["delta"],priv["window_releases"])
    # This evaluator reuses the verified E1 action branch with the group zeroed.
    # Its counterfactual live/shuffled outputs do not drive the environment.
    ev=run_dir/"evaluation";ev.mkdir()
    tested_ids=ids[:2] if args.smoke else ids
    result=evaluate_arm("clean_masked",tested_ids,cfg,model,accountant,ev,digest(ckpt),args.seed)
    (ev/"no_peer.json").write_text(json.dumps(result,indent=2))
    paired=[]
    for old,new in zip(reference_rows[:len(tested_ids)],result["episodes"],strict=True):
        assert old["episode_seed"]==new["episode_seed"] and old["initial_state_sha256"]==new["initial_state_sha256"]
        assert old["steps"]==new["steps"]==500
        paired.append(dict(episode_seed=new["episode_seed"],training_seed=args.seed,
                           live=old["deliveries"],trained_no_peer=new["deliveries"],
                           live_minus_no_peer=old["deliveries"]-new["deliveries"]))
    with (ev/"paired.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=paired[0]); w.writeheader();w.writerows(paired)
    receipt=dict(scope="engineering smoke with unmatched training budget" if args.smoke else "matched full-budget training control",
                 training_seed=args.seed,realized_train_steps=expected,checkpoint_sha256=digest(ckpt),
                 reference_checkpoint_sha256=ident["checkpoint_sha256"],actual_training_config_sha256=digest(train_dir/"config.yaml"),
                 scorer_sha256=digest(args.harness/"evaluate_peers.py"),runner_sha256=digest(Path(__file__)),
                 package_sha256=v8_hash,training_forwards_with_zero_peer=forward_counts[0],paired_episodes=len(paired))
    (run_dir/"verified.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","archive","harness","reference","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--smoke",action="store_true",help="CPU integration check only, with unequal training budgets")
    run(p.parse_args())
