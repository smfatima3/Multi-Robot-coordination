"""Audit matched left/right requests at the initial state of the two-bay probe."""
import argparse
import csv
import hashlib
import itertools
import json
from importlib import metadata
from pathlib import Path
import sys

import numpy as np
import torch
import yaml


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diff(a, b):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Nonfinite counterfactual output")
    return float((a - b).abs().max().item())


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--two-bay", type=Path, default=here.parent / "two_bay")
    parser.add_argument("--v8", type=Path, default=here.parents[1] / "v8" / "icra_paper1_experiments")
    parser.add_argument("--pilot", type=Path, default=here.parents[1] / "evidence" / "pilot")
    parser.add_argument("--out", type=Path, default=here)
    args = parser.parse_args()
    sys.path[:0] = [str(args.two_bay), str(args.v8 / "src")]
    from run_probe import SPEC, Scenario, native_hash, sensed_request, warehouse
    from icra_privacy.contexts import LAYER_NAMES, extract_contexts
    from icra_privacy.env import grid_shape
    from icra_privacy.model import HierarchicalActorCritic, alignment_weights_tensor

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    tol = 1e-6
    checkpoints, rows = {}, []
    for seed in [6101, 6102, 6103]:
        rundir = args.pilot / str(seed)
        checkpoint = rundir / "train/checkpoint.pt"
        config_path = rundir / "train/config.yaml"
        identity = json.loads((rundir / "checkpoint_identity.json").read_text())
        assert identity["checkpoint_sha256"] == sha(checkpoint) and identity["config_sha256"] == sha(config_path)
        cfg = yaml.safe_load(config_path.read_text())
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        meta = payload["extra"]
        assert meta["seed"] == seed and meta["n_agents"] == 4 and meta["global_environment_steps"] == 32768
        assert cfg["model"]["alignment_threshold"] == 0.9 and cfg["model"]["group_feature_layer"] == "individual"
        assert not cfg["privacy"]["enabled"]
        checkpoints[seed] = sha(checkpoint)
        model = HierarchicalActorCritic(meta["context_dims"], meta["n_actions"], cfg).eval()
        model.load_state_dict(payload["model_state"], strict=True)
        weights = alignment_weights_tensor(cfg, 1, torch.device("cpu"))
        rhos = torch.tensor([[cfg["privacy"]["allocation_fractions"][s] for s in LAYER_NAMES]], dtype=torch.float32)
        for d, side, heading in itertools.product(SPEC["distances_from_center"], SPEC["scout_sides"], SPEC["courier_orientations"]):
            observations, contexts, outputs = [], [], []
            for request in (0, 1):
                s = Scenario(d, side, heading, request, 0, 0)
                env, obs = warehouse(s)
                try:
                    assert sensed_request(obs[0], s.bays) is None and sensed_request(obs[1], s.bays) == request
                    observations.append([native_hash(o) for o in obs])
                    ctx = {k:torch.from_numpy(v[None]) for k, v in extract_contexts(obs, 0., grid_shape(env)).items()}
                finally:
                    env.close()
                contexts.append(ctx)
                with torch.inference_mode():
                    outputs.append(model(ctx, rhos, cfg["privacy"]["total_rho_per_release"], False, weights))
            assert observations[0][0] == observations[1][0] and observations[0][1] != observations[1][1]
            assert all(torch.equal(contexts[0][l][0,0], contexts[1][l][0,0]) for l in LAYER_NAMES)
            edges = [bool(o["group_mask"][0,0,1]) for o in outputs]
            scores = [float(o["alignment_score"][0,0,1]) for o in outputs]
            assert edges == [x > model.alignment_threshold for x in scores]
            row = dict(seed=seed, distance=d, scout_side=side, heading=heading,
                       edge_left=int(edges[0]), edge_right=int(edges[1]), score_left=scores[0],score_right=scores[1],
                       courier_obs_sha256=observations[0][0], scout_left_sha256=observations[0][1], scout_right_sha256=observations[1][1],
                       courier_native_logit_max_abs_diff=diff(*(o["logits"][0,0] for o in outputs)),
                       courier_native_greedy_flip=int(outputs[0]["logits"][0,0].argmax() != outputs[1]["logits"][0,0].argmax()))
            for layer in LAYER_NAMES:
                raw = [ctx[layer][0,1] for ctx in contexts]
                sender = [o["messages"][layer][0,1] for o in outputs]
                native, forced = [], []
                for o, edge in zip(outputs, edges):
                    published = o["messages"][layer]
                    native_agg = model.group_feature(published, o["group_mask"])[0,0]
                    forced_mask = torch.zeros_like(o["group_mask"])
                    forced_mask[0,0,1] = True
                    forced_agg = model.group_feature(published, forced_mask)[0,0]
                    assert torch.equal(native_agg, published[0,1] if edge else torch.zeros_like(native_agg))
                    assert torch.equal(forced_agg, published[0,1])
                    native.append(native_agg)
                    forced.append(forced_agg)
                for name, values in [("raw_scout",raw),("clipped_scout",sender),("native_aggregate",native),("forced_aggregate",forced)]:
                    row[f"{name}_{layer}_max_abs_diff"] = diff(*values)
            assert row["raw_scout_individual_max_abs_diff"] == row["clipped_scout_individual_max_abs_diff"] == 0.0
            rows.append(row)
    assert len(rows) == 36
    keys = [k for k in rows[0] if k.endswith("max_abs_diff")]
    stats = {}
    for key in keys:
        values = [r[key] for r in rows]
        stats[key] = {"exactly_different_pairs":sum(v != 0 for v in values),
                      "different_pairs_above_tolerance":sum(v > tol for v in values),
                      "smallest_positive":min((v for v in values if v > 0),default=None), "maximum":max(values)}
    def aggregate(rs):
        return dict(twin_pairs=len(rs),accepted_both=sum(r["edge_left"] and r["edge_right"] for r in rs),
                    accepted_neither=sum(not (r["edge_left"] or r["edge_right"]) for r in rs),
                    edge_flips=sum(r["edge_left"] != r["edge_right"] for r in rs),
                    native_greedy_action_flips=sum(r["courier_native_greedy_flip"] for r in rs))
    result = {"scope":"Clean, first-decision representation audit. Each four-agent-trained pilot is applied to two robots on a custom matched reset. No training, privacy noise, actor retuning or return is measured here.",
              "pairs":"Three checkpoint seeds times twelve geometry/heading/scout blocks, each evaluated on opposite shelf request labels. Forced edge means only scout-to-courier peer delivery. Global/zone alternate payloads are representation probes.",
              "metric":"Largest absolute coordinate difference between twin-request vectors, computed with torch.float32 on CPU. Exact nonzero and absolute > tolerance are both reported.",
              "tolerance":tol,"model_seed_checkpoint_sha256":checkpoints,
              "code_sha256":{p.name:sha(p) for p in [Path(__file__),args.two_bay/"run_probe.py",args.two_bay/"protocol.json",
                                  *[args.v8/"src/icra_privacy"/n for n in ["model.py","contexts.py","privacy.py","env.py"]]]},
              "versions":{k:metadata.version(k) for k in ["torch","numpy","gymnasium","rware"]},
              "graph_and_greedy":aggregate(rows), "by_seed":{s:aggregate([r for r in rows if r["seed"]==s]) for s in checkpoints},
              "twin_differences":stats}
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"graph":result["graph_and_greedy"],"diffs":stats}, indent=2))


if __name__ == "__main__":
    main()
