from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributions import Categorical

from .contexts import LAYER_NAMES, extract_contexts, infer_context_dimensions
from .env import grid_shape, make_rware_env, n_actions, n_agents, reset_env, step_env
from .io import load_checkpoint, write_json
from .metrics import EdgeCounts, group_size
from .model import HierarchicalActorCritic, alignment_weights_tensor
from .privacy import allocation_for_progress, privacy_report, epsilon_from_zcdp
from .repro import set_seed, runtime_manifest, source_hash
from .runtime import configure_torch_runtime


def _device(cfg: dict[str, Any]) -> torch.device:
    requested = str(cfg["training"].get("device", "cuda"))
    if not requested.startswith("cuda"):
        raise RuntimeError("GPU execution is required: set training.device=cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: install a CUDA-enabled PyTorch build and expose an NVIDIA GPU; CPU fallback is prohibited")
    return torch.device(requested)


def _batch_contexts(observations, steps, max_steps, grid_shapes, device):
    per_env = [
        extract_contexts(
            obs,
            min(float(step) / float(max_steps), 1.0),
            grid_shape=shape,
        )
        for obs, step, shape in zip(observations, steps, grid_shapes)
    ]
    return {
        layer: torch.as_tensor(
            np.stack([row[layer] for row in per_env], axis=0),
            dtype=torch.float32,
            device=device,
        )
        for layer in LAYER_NAMES
    }


def _noise(batch, agents, emb_dim, device):
    return {
        layer: torch.randn(batch, agents, emb_dim, device=device)
        for layer in LAYER_NAMES
    }


def evaluate_checkpoint(
    cfg: dict[str, Any],
    checkpoint: str | Path,
    seed: int,
    episodes: int | None = None,
    diagnostic_layer: str | None = None,
    diagnostic_std: float = 0.0,
    staleness_steps: int = 0,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    set_seed(seed, bool(cfg["training"].get("deterministic_torch", False)))
    configure_torch_runtime(cfg)
    device = _device(cfg)
    n_envs = int(cfg["environment"]["num_envs"])
    envs = [make_rware_env(cfg, seed=seed + 200003 * i) for i in range(n_envs)]
    observations = [reset_env(env, seed=seed + 200003 * i) for i, env in enumerate(envs)]
    grid_shapes = [grid_shape(env) for env in envs]
    n_agents_count = n_agents(envs[0])
    n_actions_count = n_actions(envs[0])
    dims = infer_context_dimensions(observations[0], grid_shape=grid_shapes[0]).as_dict()

    model = HierarchicalActorCritic(dims, n_actions_count, cfg).to(device)
    load_checkpoint(checkpoint, model, optimizer=None, map_location=device)
    model.eval()

    target_episodes = int(episodes or cfg["evaluation"]["episodes"])
    rng = np.random.default_rng(seed + 7717)
    step_counts = np.zeros(n_envs, dtype=np.int64)
    ep_deliveries = np.zeros(n_envs, dtype=np.float64)
    ep_returns = np.zeros(n_envs, dtype=np.float64)
    ep_lengths = np.zeros(n_envs, dtype=np.int64)
    episode_rows: list[dict[str, float]] = []
    edge_counts = EdgeCounts()
    noisy_group_sizes: list[float] = []
    clean_group_sizes: list[float] = []
    latency_ms: list[float] = []
    release_count = 0

    history = [deque(maxlen=max(int(staleness_steps) + 1, 1)) for _ in range(n_envs)]
    max_steps = int(cfg["environment"]["max_steps"])
    pcfg = cfg["privacy"]

    while len(episode_rows) < target_episodes:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        contexts = _batch_contexts(observations, step_counts, max_steps, grid_shapes, device)
        progress = step_counts.astype(np.float32) / float(max_steps)
        alloc_np = allocation_for_progress(pcfg, progress, rng)
        alloc = torch.as_tensor(alloc_np, dtype=torch.float32, device=device)
        noise_eps = _noise(n_envs, n_agents_count, model.embedding_dim, device)
        weights = alignment_weights_tensor(cfg, n_envs, device)

        stale_batch = None
        if int(staleness_steps) > 0:
            # Build the message history with the same standardized Gaussian
            # draw that will be reused for the action computation below.
            # Phase C never combines staleness with the single-layer diagnostic
            # perturbation, which keeps the stored message sample unambiguous.
            if diagnostic_layer is not None or float(diagnostic_std) > 0.0:
                raise ValueError("Staleness stress and diagnostic perturbation must be evaluated separately")
            with torch.inference_mode():
                current = model(
                    contexts=contexts,
                    allocation_fractions=alloc,
                    total_rho_per_release=float(pcfg["total_rho_per_release"]),
                    privacy_enabled=bool(pcfg["enabled"]),
                    alignment_weights=weights,
                    noise_eps=noise_eps,
                )
            for env_idx in range(n_envs):
                history[env_idx].append(
                    {layer: current["messages"][layer][env_idx].detach().clone() for layer in LAYER_NAMES}
                )
            if all(len(q) > int(staleness_steps) for q in history):
                stale_batch = {
                    layer: torch.stack([q[0][layer] for q in history], dim=0)
                    for layer in LAYER_NAMES
                }

        with torch.inference_mode():
            out = model(
                contexts=contexts,
                allocation_fractions=alloc,
                total_rho_per_release=float(pcfg["total_rho_per_release"]),
                privacy_enabled=bool(pcfg["enabled"]),
                alignment_weights=weights,
                noise_eps=noise_eps,
                diagnostic_layer=diagnostic_layer,
                diagnostic_std=float(diagnostic_std),
                stale_messages=stale_batch,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms.append((time.perf_counter() - start) * 1000.0 / float(n_envs))

        if "clipping_totals" not in locals():
            clipping_totals = {layer: [] for layer in LAYER_NAMES}
        for layer in LAYER_NAMES:
            clipping_totals[layer].append(float(out["clipping_frequency"][layer].item()))
        edge_counts.update(out["group_mask"], out["clean_group_mask"])
        noisy_group_sizes.append(group_size(out["group_mask"]))
        clean_group_sizes.append(group_size(out["clean_group_mask"]))
        release_count += n_envs * n_agents_count

        logits = out["logits"]
        if bool(cfg["evaluation"].get("deterministic_policy", True)):
            actions = torch.argmax(logits, dim=-1)
        else:
            actions = Categorical(logits=logits).sample()

        new_observations = []
        for env_idx, env in enumerate(envs):
            next_obs, rewards, done, _ = step_env(env, actions[env_idx].cpu().tolist())
            team_reward = float(np.mean(rewards))
            ep_returns[env_idx] += team_reward
            ep_deliveries[env_idx] += team_reward
            ep_lengths[env_idx] += 1
            step_counts[env_idx] += 1
            if done:
                row = {
                    "return": float(ep_returns[env_idx]),
                    "deliveries": float(ep_deliveries[env_idx]),
                    "length": float(ep_lengths[env_idx]),
                    "throughput": float(ep_deliveries[env_idx] / max(ep_lengths[env_idx], 1)),
                }
                if len(episode_rows) < target_episodes:
                    episode_rows.append(row)
                next_obs = reset_env(env)
                step_counts[env_idx] = 0
                ep_returns[env_idx] = 0.0
                ep_deliveries[env_idx] = 0.0
                ep_lengths[env_idx] = 0
                history[env_idx].clear()
            new_observations.append(next_obs)
        observations = new_observations

    for env in envs:
        env.close()

    def arr(name: str) -> np.ndarray:
        return np.asarray([row[name] for row in episode_rows], dtype=np.float64)

    result: dict[str, Any] = {
        "evaluation_seed": int(seed),
        "episodes": int(len(episode_rows)),
        "throughput_mean": float(arr("throughput").mean()),
        "throughput_std": float(arr("throughput").std(ddof=1)) if len(episode_rows) > 1 else 0.0,
        "deliveries_mean": float(arr("deliveries").mean()),
        "episode_length_mean": float(arr("length").mean()),
        "return_mean": float(arr("return").mean()),
        "latency_scope": "amortized batched decision computation per environment, including context and staleness preparation; excludes environment step and network transport",
        "decision_latency_ms_mean": float(np.mean(latency_ms)),
        "decision_latency_ms_p95": float(np.percentile(latency_ms, 95)),
        "noisy_group_size_mean": float(np.mean(noisy_group_sizes)),
        "clean_group_size_mean": float(np.mean(clean_group_sizes)),
        "message_releases": int(release_count),
        "sender_payload_bytes_per_release": int(
            len(LAYER_NAMES) * model.embedding_dim * torch.tensor([], dtype=torch.float32).element_size()
        ),
        "network_payload_bytes_per_release": int(
            len(LAYER_NAMES)
            * model.embedding_dim
            * torch.tensor([], dtype=torch.float32).element_size()
            * max(n_agents_count - 1, 0)
        ),
        "diagnostic_layer": diagnostic_layer,
        "diagnostic_std": float(diagnostic_std),
        "staleness_steps": int(staleness_steps),
    }
    result.update(edge_counts.as_metrics())

    if bool(pcfg["enabled"]):
        fractions = pcfg.get("allocation_fractions", {name: 1.0 / 3.0 for name in LAYER_NAMES})
        report = privacy_report(
            total_rho_per_release=float(pcfg["total_rho_per_release"]),
            fractions=fractions,
            clip_norms=cfg["model"]["message_clip_norms"],
            delta=float(pcfg["delta"]),
            window_releases=int(pcfg["window_releases"]),
        )
        result.update(
            {
                "rho_per_release": report.total_rho_per_release,
                "privacy_window_releases": report.window_releases,
                "epsilon_window": report.epsilon_window,
                "delta": report.delta,
                "rho_episode_cap": report.total_rho_per_release * max_steps,
                "epsilon_episode_cap": epsilon_from_zcdp(report.total_rho_per_release * max_steps, report.delta),
                "episode_release_cap": max_steps,
                "privacy_scope": "ideal Gaussian communication mechanism for fixed input streams; not closed-loop trajectory or training privacy",
            }
        )
    else:
        result.update(
            {
                "rho_per_release": None,
                "privacy_window_releases": None,
                "epsilon_window": None,
                "delta": None,
            }
        )

    result["clipping_frequency"] = {layer: float(np.mean(values)) for layer, values in clipping_totals.items()}
    if output_json is not None:
        write_json(output_json, {"summary": result, "episodes": episode_rows, "manifest": runtime_manifest(seed, cfg), "checkpoint": str(checkpoint), "checkpoint_sha256": __import__("hashlib").sha256(Path(checkpoint).read_bytes()).hexdigest()})
    return result
