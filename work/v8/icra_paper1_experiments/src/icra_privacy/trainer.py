from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .contexts import LAYER_NAMES, extract_contexts, infer_context_dimensions
from .env import grid_shape, make_rware_env, n_actions, n_agents, reset_env, step_env
from .io import append_jsonl, ensure_dir, save_checkpoint, write_json, write_yaml
from .model import HierarchicalActorCritic, alignment_weights_tensor
from .privacy import allocation_for_progress, privacy_report
from .repro import runtime_manifest, set_seed
from .runtime import configure_torch_runtime, make_adam


def _device_from_cfg(cfg: dict[str, Any]) -> torch.device:
    requested = str(cfg["training"].get("device", "cuda"))
    if not requested.startswith("cuda"):
        raise RuntimeError("GPU execution is required: set training.device=cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: install a CUDA-enabled PyTorch build and expose an NVIDIA GPU; CPU fallback is prohibited")
    return torch.device(requested)


def _contexts_to_torch(batch: list[dict[str, np.ndarray]], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        layer: torch.as_tensor(np.stack([row[layer] for row in batch], axis=0), dtype=torch.float32, device=device)
        for layer in LAYER_NAMES
    }


def _current_contexts(
    observations,
    step_counts: np.ndarray,
    max_steps: int,
    grid_shapes: list[tuple[int, int]],
) -> list[dict[str, np.ndarray]]:
    rows: list[dict[str, np.ndarray]] = []
    for obs, step_count, shape in zip(observations, step_counts, grid_shapes):
        progress = min(float(step_count) / float(max_steps), 1.0)
        rows.append(extract_contexts(obs, progress=progress, grid_shape=shape))
    return rows


def _noise_eps(batch_size: int, n_agents_count: int, emb_dim: int, device: torch.device):
    return {
        layer: torch.randn(batch_size, n_agents_count, emb_dim, device=device)
        for layer in LAYER_NAMES
    }


def _stack_time_contexts(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {layer: torch.stack([x[layer] for x in rows], dim=0) for layer in LAYER_NAMES}


def _flatten_time_env(x: torch.Tensor) -> torch.Tensor:
    if x.ndim < 2:
        raise ValueError("Expected time and environment dimensions")
    return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])


def _train_impl(cfg: dict[str, Any], seed: int, run_dir: str | Path) -> Path:
    run_dir = ensure_dir(run_dir)
    write_yaml(run_dir / "config.yaml", cfg)
    set_seed(seed, bool(cfg["training"].get("deterministic_torch", False)))
    configure_torch_runtime(cfg)
    write_json(run_dir / "manifest.json", runtime_manifest(seed, cfg))

    device = _device_from_cfg(cfg)
    n_envs = int(cfg["environment"]["num_envs"])
    envs = [make_rware_env(cfg, seed=seed + 100003 * idx) for idx in range(n_envs)]
    observations = [reset_env(env, seed=seed + 100003 * idx) for idx, env in enumerate(envs)]
    grid_shapes = [grid_shape(env) for env in envs]
    n_agents_count = n_agents(envs[0])
    if any(n_agents(env) != n_agents_count for env in envs):
        raise RuntimeError("All parallel environments must have the same number of agents")
    n_actions_count = n_actions(envs[0])

    dims = infer_context_dimensions(observations[0], grid_shape=grid_shapes[0]).as_dict()
    model = HierarchicalActorCritic(dims, n_actions_count, cfg).to(device)
    optimizer = make_adam(
        model.parameters(),
        learning_rate=float(cfg["training"]["learning_rate"]),
        eps=1e-5,
        cfg=cfg,
        device=device,
    )

    tcfg = cfg["training"]
    rollout_steps = int(tcfg["rollout_steps"])
    total_env_steps = int(tcfg["total_environment_steps"])
    updates = math.ceil(total_env_steps / (rollout_steps * n_envs))
    rng = np.random.default_rng(seed + 99173)
    step_counts = np.zeros(n_envs, dtype=np.int64)
    episode_returns = np.zeros(n_envs, dtype=np.float64)
    episode_deliveries = np.zeros(n_envs, dtype=np.float64)
    episode_lengths = np.zeros(n_envs, dtype=np.int64)
    completed_episodes = 0
    global_steps = 0

    privacy_cfg = cfg["privacy"]
    if bool(privacy_cfg["enabled"]):
        report = privacy_report(
            total_rho_per_release=float(privacy_cfg["total_rho_per_release"]),
            fractions=privacy_cfg.get("allocation_fractions", {x: 1.0 / 3.0 for x in LAYER_NAMES}),
            clip_norms=cfg["model"]["message_clip_norms"],
            delta=float(privacy_cfg["delta"]),
            window_releases=int(privacy_cfg["window_releases"]),
        )
        write_json(run_dir / "privacy_reference.json", report.as_dict())

    for update in range(updates):
        if bool(tcfg.get("anneal_learning_rate", True)):
            frac = 1.0 - (update / max(updates - 1, 1))
            lr_now = frac * float(tcfg["learning_rate"])
            for group in optimizer.param_groups:
                group["lr"] = lr_now

        b_contexts: list[dict[str, torch.Tensor]] = []
        b_alloc: list[torch.Tensor] = []
        b_noise: list[dict[str, torch.Tensor]] = []
        b_actions: list[torch.Tensor] = []
        b_logprobs: list[torch.Tensor] = []
        b_values: list[torch.Tensor] = []
        b_rewards: list[torch.Tensor] = []
        b_dones: list[torch.Tensor] = []

        model.eval()
        for _ in range(rollout_steps):
            context_rows = _current_contexts(observations, step_counts, int(cfg["environment"]["max_steps"]), grid_shapes)
            contexts_t = _contexts_to_torch(context_rows, device)
            progress = step_counts.astype(np.float32) / float(cfg["environment"]["max_steps"])
            alloc_np = allocation_for_progress(privacy_cfg, progress, rng)
            alloc_t = torch.as_tensor(alloc_np, dtype=torch.float32, device=device)
            noise = _noise_eps(n_envs, n_agents_count, model.embedding_dim, device)
            weights = alignment_weights_tensor(cfg, n_envs, device)

            with torch.inference_mode():
                out = model(
                    contexts=contexts_t,
                    allocation_fractions=alloc_t,
                    total_rho_per_release=float(privacy_cfg["total_rho_per_release"]),
                    privacy_enabled=bool(privacy_cfg["enabled"]),
                    alignment_weights=weights,
                    noise_eps=noise,
                )
                dist = Categorical(logits=out["logits"])
                actions = dist.sample()
                logprobs = dist.log_prob(actions)
                values = out["value"]

            rewards_arr = np.zeros(n_envs, dtype=np.float32)
            dones_arr = np.zeros(n_envs, dtype=np.float32)
            new_observations: list[tuple[Any, ...]] = []
            for env_idx, env in enumerate(envs):
                next_obs, rewards, done, _ = step_env(env, actions[env_idx].detach().cpu().tolist())
                team_reward = float(np.mean(rewards))
                rewards_arr[env_idx] = team_reward
                dones_arr[env_idx] = float(done)
                episode_returns[env_idx] += team_reward
                episode_deliveries[env_idx] += team_reward
                episode_lengths[env_idx] += 1
                step_counts[env_idx] += 1
                global_steps += 1
                if done:
                    throughput = episode_deliveries[env_idx] / max(episode_lengths[env_idx], 1)
                    append_jsonl(
                        run_dir / "episodes.jsonl",
                        {
                            "episode": completed_episodes,
                            "env_index": env_idx,
                            "return": float(episode_returns[env_idx]),
                            "deliveries": float(episode_deliveries[env_idx]),
                            "length": int(episode_lengths[env_idx]),
                            "throughput": float(throughput),
                            "global_environment_steps": global_steps,
                        },
                    )
                    completed_episodes += 1
                    next_obs = reset_env(env)
                    step_counts[env_idx] = 0
                    episode_returns[env_idx] = 0.0
                    episode_deliveries[env_idx] = 0.0
                    episode_lengths[env_idx] = 0
                new_observations.append(next_obs)
            observations = new_observations

            b_contexts.append({k: v.detach() for k, v in contexts_t.items()})
            b_alloc.append(alloc_t.detach())
            b_noise.append({k: v.detach() for k, v in noise.items()})
            b_actions.append(actions.detach())
            b_logprobs.append(logprobs.detach())
            b_values.append(values.detach())
            b_rewards.append(torch.as_tensor(rewards_arr, dtype=torch.float32, device=device))
            b_dones.append(torch.as_tensor(dones_arr, dtype=torch.float32, device=device))

        context_rows = _current_contexts(observations, step_counts, int(cfg["environment"]["max_steps"]), grid_shapes)
        final_contexts = _contexts_to_torch(context_rows, device)
        progress = step_counts.astype(np.float32) / float(cfg["environment"]["max_steps"])
        final_alloc = torch.as_tensor(allocation_for_progress(privacy_cfg, progress, rng), dtype=torch.float32, device=device)
        final_noise = _noise_eps(n_envs, n_agents_count, model.embedding_dim, device)
        with torch.inference_mode():
            final_value = model(
                contexts=final_contexts,
                allocation_fractions=final_alloc,
                total_rho_per_release=float(privacy_cfg["total_rho_per_release"]),
                privacy_enabled=bool(privacy_cfg["enabled"]),
                alignment_weights=alignment_weights_tensor(cfg, n_envs, device),
                noise_eps=final_noise,
            )["value"]

        rewards = torch.stack(b_rewards, dim=0)
        dones = torch.stack(b_dones, dim=0)
        values = torch.stack(b_values, dim=0)
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros(n_envs, dtype=torch.float32, device=device)
        gamma = float(tcfg["gamma"])
        gae_lambda = float(tcfg["gae_lambda"])
        for t in reversed(range(rollout_steps)):
            if t == rollout_steps - 1:
                next_values = final_value
            else:
                next_values = values[t + 1]
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_values * nonterminal - values[t]
            last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values

        flat_contexts = {layer: _flatten_time_env(_stack_time_contexts(b_contexts)[layer]) for layer in LAYER_NAMES}
        flat_alloc = _flatten_time_env(torch.stack(b_alloc, dim=0))
        flat_noise = {
            layer: _flatten_time_env(torch.stack([row[layer] for row in b_noise], dim=0))
            for layer in LAYER_NAMES
        }
        flat_actions = _flatten_time_env(torch.stack(b_actions, dim=0))
        flat_old_logprobs = _flatten_time_env(torch.stack(b_logprobs, dim=0))
        flat_adv = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)
        flat_old_values = values.reshape(-1)
        batch_size = flat_adv.shape[0]
        minibatch_size = min(int(tcfg["minibatch_env_steps"]), batch_size)
        indices = np.arange(batch_size)

        model.train()
        epoch_losses: list[float] = []
        for _epoch in range(int(tcfg["update_epochs"])):
            rng.shuffle(indices)
            for start in range(0, batch_size, minibatch_size):
                mb_np = indices[start : start + minibatch_size]
                mb = torch.as_tensor(mb_np, dtype=torch.long, device=device)
                mb_contexts = {layer: flat_contexts[layer][mb] for layer in LAYER_NAMES}
                mb_noise = {layer: flat_noise[layer][mb] for layer in LAYER_NAMES}
                out = model(
                    contexts=mb_contexts,
                    allocation_fractions=flat_alloc[mb],
                    total_rho_per_release=float(privacy_cfg["total_rho_per_release"]),
                    privacy_enabled=bool(privacy_cfg["enabled"]),
                    alignment_weights=alignment_weights_tensor(cfg, len(mb_np), device),
                    noise_eps=mb_noise,
                )
                dist = Categorical(logits=out["logits"])
                new_logprob = dist.log_prob(flat_actions[mb])
                entropy = dist.entropy().mean()
                logratio = new_logprob - flat_old_logprobs[mb]
                ratio = logratio.exp()

                adv = flat_adv[mb]
                if bool(tcfg.get("normalize_advantage", True)) and adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
                adv_agents = adv[:, None].expand_as(ratio)
                pg_loss1 = -adv_agents * ratio
                pg_loss2 = -adv_agents * torch.clamp(
                    ratio,
                    1.0 - float(tcfg["clip_coef"]),
                    1.0 + float(tcfg["clip_coef"]),
                )
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                new_value = out["value"]
                value_pred_clipped = flat_old_values[mb] + torch.clamp(
                    new_value - flat_old_values[mb],
                    -float(tcfg["clip_coef"]),
                    float(tcfg["clip_coef"]),
                )
                v_loss_unclipped = (new_value - flat_returns[mb]) ** 2
                v_loss_clipped = (value_pred_clipped - flat_returns[mb]) ** 2
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                loss = (
                    policy_loss
                    + float(tcfg["value_coef"]) * value_loss
                    - float(tcfg["entropy_coef"]) * entropy
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["max_grad_norm"]))
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))

        append_jsonl(
            run_dir / "updates.jsonl",
            {
                "update": update,
                "updates_total": updates,
                "global_environment_steps": global_steps,
                "completed_episodes": completed_episodes,
                "loss_mean": float(np.mean(epoch_losses)) if epoch_losses else None,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "wall_time": time.time(),
            },
        )

        checkpoint_every = int(tcfg.get("checkpoint_every_updates", 100))
        if (update + 1) % checkpoint_every == 0 or update == updates - 1:
            save_checkpoint(
                run_dir / "checkpoint.pt",
                model,
                optimizer,
                {
                    "seed": seed,
                    "update": update,
                    "context_dims": dims,
                    "n_actions": n_actions_count,
                    "n_agents": n_agents_count,
                    "global_environment_steps": global_steps,
                },
            )

    for env in envs:
        env.close()
    return run_dir / "checkpoint.pt"


def train(cfg: dict[str, Any], seed: int, run_dir: str | Path) -> Path:
    """Train one run and persist explicit run status for reproducibility."""
    import traceback

    run_dir = ensure_dir(run_dir)
    if any((run_dir / name).exists() for name in ("status.json", "checkpoint.pt", "updates.jsonl")):
        raise RuntimeError("Run directory already contains evidence. Use a new directory; do not overwrite or append a new run.")
    status_path = run_dir / "status.json"
    write_json(status_path, {"state": "running", "seed": int(seed), "started_unix": time.time()})
    try:
        checkpoint = _train_impl(cfg, seed=seed, run_dir=run_dir)
        write_json(
            status_path,
            {
                "state": "completed",
                "seed": int(seed),
                "finished_unix": time.time(),
                "checkpoint": str(checkpoint),
            },
        )
        return checkpoint
    except Exception as exc:
        write_json(
            status_path,
            {
                "state": "failed",
                "seed": int(seed),
                "finished_unix": time.time(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
