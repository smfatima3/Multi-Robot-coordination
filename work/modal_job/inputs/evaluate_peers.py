"""Paired counterfactuals and closed-loop rollouts on the original V8 receiver."""
import hashlib
import json
import math
import time

import numpy as np
import torch
import yaml

from common import HERE, PROTOCOL, digest, setup


def queue_ids(env):
    return tuple(shelf.id for shelf in env.unwrapped.request_queue)


def initial_hash(env):
    raw = env.unwrapped
    initial = [raw.grid.tolist(), queue_ids(env),
               [(a.id, int(a.x), int(a.y), int(a.dir.value)) for a in raw.agents]]
    return hashlib.sha256(json.dumps(initial).encode()).hexdigest()


def shuffled_group(payload, mask, offsets):
    # Each receiver independently permutes its other three possible senders.
    # A nonzero cyclic shift is a derangement, and can never use self as donor.
    # The mask and degree stay fixed, including empty and full neighborhoods.
    batch, agents, _ = payload.shape
    others = torch.arange(agents).expand(agents, agents)[~torch.eye(agents, dtype=torch.bool)].view(agents, agents-1)
    slots = (torch.arange(agents-1)[None, None, :] + offsets[:, :, None]) % (agents-1)
    donors = others.expand(batch, -1, -1).gather(2, slots)
    eligible = mask.gather(2, others.expand(batch, -1, -1))
    values = payload[torch.arange(batch)[:, None, None], donors]
    return (values * eligible.unsqueeze(-1)).sum(2) / eligible.sum(2, keepdim=True).clamp(min=1)


def samples(seed, horizon, n_agents, dim, num_actions):
    noise = torch.randn((horizon, 3, n_agents, dim), generator=torch.Generator().manual_seed(seed + 20000000))
    shift = np.random.default_rng(seed + 40000000).integers(1, n_agents-1, (horizon, n_agents))
    random_actions = np.random.default_rng(seed + 60000000).integers(num_actions, size=(horizon, n_agents))
    return noise, shift, random_actions


@torch.inference_mode()
def evaluate_arm(arm, ids, cfg, model, accountant, folder, checkpoint_hash, train_seed):
    from icra_privacy.contexts import LAYER_NAMES, extract_contexts
    from icra_privacy.env import grid_shape, make_rware_env, reset_env, step_env
    from icra_privacy.model import alignment_weights_tensor
    from rware.warehouse import Action

    horizon = cfg["environment"]["max_steps"]
    envs = [make_rware_env(cfg) for _ in ids]
    batch = len(ids)
    robots = envs[0].unwrapped.n_agents
    dims = model.embedding_dim
    shapes = [grid_shape(e) for e in envs]
    obs = [reset_env(e, seed) for e, seed in zip(envs, ids)]
    starting = [initial_hash(e) for e in envs]
    assert all(len(queue_ids(e)) == 4 and e.unwrapped.msg_bits == 0 for e in envs)
    private = arm.startswith("private_")
    use_model = arm != "random"
    rng = [samples(seed, horizon, robots, dims, model.n_actions) for seed in ids]
    noise = torch.stack([t[0] for t in rng], dim=1)
    shifts = torch.from_numpy(np.stack([t[1] for t in rng], axis=1))
    random_actions = np.stack([t[2] for t in rng], axis=1)
    pair = torch.triu_indices(robots, robots, offset=1)
    weights = alignment_weights_tensor(cfg, batch, torch.device("cpu"))
    trace = {k: np.zeros((horizon, batch, robots), dtype=np.uint8) for k in
             ("action", "blocked_forward", "action_live", "action_masked", "action_shuffled", "nonzero_group")}
    for k in ("live_graph", "clean_graph"):
        trace[k] = np.zeros((horizon, batch, pair.shape[1]), dtype=np.uint8)
    trace["deliveries"] = np.zeros((horizon, batch), dtype=np.uint8)
    trace["clipped"] = np.zeros((horizon, batch, 3), dtype=np.uint8)
    forward_ms = []
    capture = []
    hook = model.actor.register_forward_pre_hook(lambda module, args: capture.append(args[0]))
    try:
        for t in range(horizon):
            if use_model:
                contexts = [extract_contexts(o, t/horizon, shape) for o, shape in zip(obs, shapes)]
                inputs = {layer: torch.from_numpy(np.stack([x[layer] for x in contexts])) for layer in LAYER_NAMES}
                eps = {layer: noise[t, :, i] for i, layer in enumerate(LAYER_NAMES)}
                t0 = time.perf_counter_ns()
                result = model(inputs, weights, accountant.total_rho_per_release, private, weights, noise_eps=eps)
                forward_ms.append((time.perf_counter_ns()-t0)/1e6)
                original = capture.pop()
                group = original[:, :, -dims:]
                mask = result["group_mask"]
                assert not mask.diagonal(dim1=1, dim2=2).any() and torch.equal(mask, mask.transpose(1,2))
                if not torch.isfinite(original).all() or not torch.isfinite(result["logits"]).all():
                    raise ValueError("Nonfinite policy input or logits")
                group_shuffled = shuffled_group(result["messages"][model.group_feature_layer], mask, shifts[t])
                packed = torch.cat([original[:,:,:-dims].repeat(2,1,1),
                                    torch.cat([torch.zeros_like(group), group_shuffled])], dim=-1)
                # Keep each counterfactual's batch shape identical to native inference.
                alt = []
                for variant in packed.split(batch):
                    alt.append(model.actor(variant))
                    capture.pop()
                empty = ~mask.any(dim=2)
                if empty.any():
                    for logits in alt:
                        if not torch.equal(result["logits"][empty], logits[empty]):
                            raise RuntimeError("Empty-neighborhood counterfactual changed logits")
                actions = [x.argmax(dim=2).numpy() for x in (result["logits"], *alt)]
                for label, a in zip(("action_live","action_masked","action_shuffled"), actions):
                    trace[label][t] = a
                executed = dict(zip(("live", "masked", "shuffled"), actions))[arm.split("_")[1]]
                trace["nonzero_group"][t] = group.ne(0).any(dim=-1).numpy()
                trace["live_graph"][t] = mask[:,pair[0],pair[1]].numpy()
                trace["clean_graph"][t] = result["clean_group_mask"][:,pair[0],pair[1]].numpy()
                for i in range(3):
                    own = original[:, :, i*dims:(i+1)*dims]
                    trace["clipped"][t,:,i] = (own.norm(dim=2)>model.clip_norms[LAYER_NAMES[i]]).sum(1).numpy()
            else:
                executed = random_actions[t]
            trace["action"][t] = executed
            for i, env in enumerate(envs):
                before = queue_ids(env)
                obs[i], rewards, done, _ = step_env(env, executed[i].tolist())
                after = queue_ids(env)
                events = sum(a != b for a, b in zip(before, after, strict=True))
                if rewards != [float(events)]*robots or done != (t == horizon-1):
                    raise ValueError(f"RWARE reward / horizon mismatch: {ids[i]}, {t}, {events}, {rewards}, {done}")
                trace["deliveries"][t,i] = events
                trace["blocked_forward"][t,i] = [
                    action == Action.FORWARD.value and (agent.x,agent.y) == (agent.prev_x,agent.prev_y)
                    for action,agent in zip(executed[i],env.unwrapped.agents)
                ]
    finally:
        hook.remove()
        for env in envs:
            env.close()
    # Undefined model fields are omitted from the random control.
    if not use_model:
        trace = {k: trace[k] for k in ("action","deliveries","blocked_forward")}
    output = folder / f"{arm}.npz"
    np.savez_compressed(output, episode_ids=ids, **trace)
    rows = []
    for i, seed in enumerate(ids):
        a = trace["action"][:,i]
        events = trace["deliveries"][:,i]
        row = dict(training_seed=train_seed, episode_seed=seed, arm=arm, initial_state_sha256=starting[i],
                   checkpoint_sha256=checkpoint_hash if use_model else None, steps=horizon,
                   deliveries=int(events.sum()), throughput=float(events.sum()/horizon),
                   action_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                   blocked_forward=int(trace["blocked_forward"][:,i].sum()), noop=int((a==Action.NOOP.value).sum()))
        if use_model:
            graph = trace["live_graph"][:,i].astype(bool)
            clean = trace["clean_graph"][:,i].astype(bool)
            cnt = trace["nonzero_group"][:,i]
            nonempty = np.zeros((horizon, robots), bool)
            for k,(u,v) in enumerate(pair.T.tolist()):
                nonempty[:,u] |= graph[:,k]
                nonempty[:,v] |= graph[:,k]
            changes = trace["action_live"][:,i] != trace["action_masked"][:,i]
            row.update(eligible_pairs=int(graph.size), edges=int(graph.sum()), steps_any_edge=int(graph.any(1).sum()),
                       receivers=robots*horizon, nonempty_receivers=int(nonempty.sum()),
                       nonzero_aggregates=int(cnt.sum()), steps_nonzero=int(cnt.any(1).sum()),
                       same_state_action_changes=int(changes.sum()), same_state_team_changes=int(changes.any(1).sum()),
                       live_shuffle_action_changes=int((trace["action_live"][:,i]!=trace["action_shuffled"][:,i]).sum()),
                       clean_edges=int(clean.sum()), graph_overlap=int((clean & graph).sum()), graph_union=int((clean | graph).sum()),
                       clip_counts=trace["clipped"][:,i].sum(0).astype(int).tolist(),
                       noise_seed=seed+20000000 if private else None, shuffle_seed=seed+40000000,
                       sender_releases=horizon if private else 0, composed_rho=accountant.total_rho_per_release*horizon if private else None,
                       sender_epsilon=accountant.epsilon_window if private else None)
        else:
            row["random_action_seed"] = seed+60000000
        rows.append(row)
    return dict(episodes=rows, trace_sha256=digest(output), forward_batch_size=batch,
                native_forward_batch_ms_median=float(np.median(forward_ms)) if forward_ms else None)


def main():
    args, spec, cfg, run = setup()
    from icra_privacy.model import HierarchicalActorCritic
    from icra_privacy.privacy import per_release_rho_from_window_epsilon, privacy_report
    folder = run / "evaluation"
    checkpoint = run / "train/checkpoint.pt"
    identity = json.loads((run / "checkpoint_identity.json").read_text())
    assert identity["seed"] == args.seed and identity["profile"] == args.profile
    assert identity["v8_archive_sha256"] == digest(args.archive)
    assert identity["checkpoint_sha256"] == digest(checkpoint) and identity["protocol_sha256"] == digest(HERE/"protocol.json")
    assert identity["config_sha256"] == digest(run/"train/config.yaml") and yaml.safe_load((run/"train/config.yaml").read_text()) == cfg
    assert json.loads((run/"train/status.json").read_text())["state"] == "completed"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = payload["extra"]
    block = spec["num_envs"]*cfg["training"]["rollout_steps"]
    assert meta["seed"] == args.seed and meta["global_environment_steps"] == math.ceil(spec["steps"]/block)*block
    assert meta["context_dims"] == {"global":8, "zone":12, "individual":8} and meta["n_agents"] == 4 and meta["n_actions"] == 5
    model = HierarchicalActorCritic(meta["context_dims"],meta["n_actions"],cfg).eval()
    model.load_state_dict(payload["model_state"], strict=True)
    torch.set_float32_matmul_precision("highest")
    priv = cfg["privacy"]
    rho = per_release_rho_from_window_epsilon(PROTOCOL["private_epsilon_episode"],priv["delta"],priv["window_releases"])
    accountant = privacy_report(rho,priv["allocation_fractions"],cfg["model"]["message_clip_norms"],priv["delta"],priv["window_releases"])
    assert math.isclose(accountant.epsilon_window,20) and priv["window_releases"] == cfg["environment"]["max_steps"] == 500
    ids = [10000000+1000*args.seed+i for i in range(spec["episodes_per_seed"])]
    folder.mkdir(exist_ok=False)
    arm_results = {}
    for arm in PROTOCOL["arms"]:
        arm_results[arm] = evaluate_arm(arm,ids,cfg,model,accountant,folder,identity["checkpoint_sha256"],args.seed)
        (folder/f"{arm}.json").write_text(json.dumps(arm_results[arm],indent=2))
        print(args.seed,arm,"complete",flush=True)
    for i in range(len(ids)):
        rows = {k:v["episodes"][i] for k,v in arm_results.items()}
        assert len({r["initial_state_sha256"] for r in rows.values()}) == 1
        if rows["private_live"]["edges"] == 0:
            for arm in ("private_masked","private_shuffled"):
                for k in ("action_sha256","deliveries","edges"):
                    assert rows["private_live"][k] == rows[arm][k]
    (folder/"verified.json").write_text(json.dumps(dict(accountant=accountant.as_dict(), checkpoint=identity,
        eval_script_sha256=digest(__file__), train_steps=meta["global_environment_steps"],
        model_parameters=sum(p.numel() for p in model.parameters()), evaluation_device="cpu",
        episodes_per_arm=len(ids), arms=list(arm_results)),indent=2))


if __name__ == "__main__":
    main()
