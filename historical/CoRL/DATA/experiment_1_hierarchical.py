"""
Experiment 1: No-privacy hierarchical contextual alignment.

Paper 1, Sub-experiment 1.

Each robot computes three context embeddings (global, fleet-zone, individual),
pairwise cosine-similarity alignment determines coordination groups
(alpha > tau), and per-robot policies (with shared parameters) condition on
both individual and group-aggregated features. No differential privacy yet;
this experiment establishes that the hierarchy mechanism can match or
approach the centralized baseline before noise is introduced.

Run:
    python experiment_1_hierarchical.py
    python experiment_1_hierarchical.py --tau 0.65 --total_timesteps 2000000

Outputs (saved to ./results/exp1/):
    metrics.npz         - per-update arrays: returns, task_completion,
                          collisions, mean_group_size
    training_curves.png - 4-panel plot of training progress
    config.txt          - hyperparameters used
"""

import argparse
import os
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn
import optax
import distrax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState


# ============================================================================
# Environment constants  (SAME as experiment_0 — kept inline for self-containment)
# ============================================================================
GRID_SIZE = 10
N_ROBOTS = 5
N_TASKS = 10
MAX_STEPS = 200
N_ACTIONS = 5

ACTION_DELTAS = jnp.array(
    [[0, 1], [0, -1], [-1, 0], [1, 0], [0, 0]], dtype=jnp.int32
)

OBS_DIM = N_ROBOTS * 2 + N_TASKS * 2 + N_TASKS

REWARD_TASK = 5.0
REWARD_COLLISION = -0.1
REWARD_STEP_AFTER_FIRST = -0.005
DEADLINE_STEPS = 100


# ============================================================================
# Warehouse environment (identical to experiment_0)
# ============================================================================
class EnvState(NamedTuple):
    robot_positions: jnp.ndarray
    task_positions: jnp.ndarray
    task_done: jnp.ndarray
    step: jnp.ndarray
    first_task_completed: jnp.ndarray
    steps_since_last_completion: jnp.ndarray


def get_obs(state: EnvState) -> jnp.ndarray:
    robot_flat = state.robot_positions.flatten().astype(jnp.float32) / GRID_SIZE
    task_flat = state.task_positions.flatten().astype(jnp.float32) / GRID_SIZE
    done_flat = state.task_done.astype(jnp.float32)
    return jnp.concatenate([robot_flat, task_flat, done_flat])


def env_reset(key):
    key_r, key_t = jax.random.split(key)
    robot_positions = jax.random.randint(key_r, (N_ROBOTS, 2), 0, GRID_SIZE)
    task_positions = jax.random.randint(key_t, (N_TASKS, 2), 0, GRID_SIZE)
    task_done = jnp.zeros(N_TASKS, dtype=jnp.bool_)
    state = EnvState(
        robot_positions=robot_positions,
        task_positions=task_positions,
        task_done=task_done,
        step=jnp.array(0),
        first_task_completed=jnp.array(False),
        steps_since_last_completion=jnp.array(0),
    )
    return get_obs(state), state


def env_step(key, state: EnvState, actions: jnp.ndarray):
    deltas = ACTION_DELTAS[actions]
    new_positions = state.robot_positions + deltas
    new_positions = jnp.clip(new_positions, 0, GRID_SIZE - 1)

    diffs = new_positions[:, None, :] - new_positions[None, :, :]
    same_pos = jnp.all(diffs == 0, axis=-1)
    same_pos = same_pos & (~jnp.eye(N_ROBOTS, dtype=jnp.bool_))
    n_collisions = jnp.sum(jnp.any(same_pos, axis=-1)) / 2.0

    robot_at_task = jnp.all(
        new_positions[:, None, :] == state.task_positions[None, :, :], axis=-1
    )
    task_visited = jnp.any(robot_at_task, axis=0)
    newly_completed = task_visited & (~state.task_done)
    new_task_done = state.task_done | task_visited
    n_completed = jnp.sum(newly_completed).astype(jnp.float32)
    any_completed_this_step = n_completed > 0

    new_first_task_completed = state.first_task_completed | any_completed_this_step
    new_steps_since = jnp.where(
        any_completed_this_step,
        jnp.int32(0),
        state.steps_since_last_completion + 1,
    )

    step_penalty = jnp.where(
        state.first_task_completed, REWARD_STEP_AFTER_FIRST * N_ROBOTS, 0.0
    )
    reward = (
        REWARD_TASK * n_completed
        + REWARD_COLLISION * n_collisions
        + step_penalty
    )

    new_step = state.step + 1
    all_done = jnp.all(new_task_done)
    timeout = new_step >= MAX_STEPS
    deadline_failure = new_steps_since >= DEADLINE_STEPS
    done = all_done | timeout | deadline_failure

    new_state = EnvState(
        robot_positions=new_positions,
        task_positions=state.task_positions,
        task_done=new_task_done,
        step=new_step,
        first_task_completed=new_first_task_completed,
        steps_since_last_completion=new_steps_since,
    )
    reset_obs, reset_state = env_reset(key)
    obs, state_out = jax.lax.cond(
        done,
        lambda: (reset_obs, reset_state),
        lambda: (get_obs(new_state), new_state),
    )
    info = {
        "task_completion_rate": jnp.sum(new_task_done) / N_TASKS,
        "n_collisions": n_collisions,
        "returned_episode": done.astype(jnp.float32),
        "deadline_failure": deadline_failure.astype(jnp.float32),
        "all_tasks_done": all_done.astype(jnp.float32),
    }
    return obs, state_out, reward, done, info


# ============================================================================
# Hierarchical actor-critic with three-layer contextual alignment
# ============================================================================
class HierarchicalActorCritic(nn.Module):
    """Three-layer contextual alignment:
        C_g (global) — fleet-wide stats, broadcast to all robots
        C_s (zone)   — quadrant-level aggregation per robot
        C_i (individual) — per-robot local features

    alpha_ij = lam_g * cos(C_g_i, C_g_j) + lam_s * cos(C_s_i, C_s_j)
                                         + lam_i * cos(C_i_i, C_i_j)
    Coordination group of robot i = {j != i : alpha_ij > tau}
    Group features = mean of group members' C_i (fall back to own C_i if empty).
    Per-robot policy conditions on concat(C_g, C_s_i, C_i_i, group_feat_i).
    Critic is centralized: sees the flattened joint feature vector.
    """

    embed_dim: int = 32
    hidden: int = 64
    tau: float = 0.65
    lam_g: float = 1.0 / 3.0
    lam_s: float = 1.0 / 3.0
    lam_i: float = 1.0 / 3.0

    @nn.compact
    def __call__(self, x):
        batch = x.shape[:-1]

        # ---- parse observation into structured pieces -------------------
        robot_pos = x[..., : N_ROBOTS * 2].reshape(*batch, N_ROBOTS, 2)
        task_pos = x[..., N_ROBOTS * 2 : N_ROBOTS * 2 + N_TASKS * 2].reshape(
            *batch, N_TASKS, 2
        )
        task_done = x[..., -N_TASKS:]

        # ---- C_g : global context (shared across all robots) -----------
        fleet_centroid = robot_pos.mean(axis=-2)                       # (..., 2)
        pending = jnp.mean(1.0 - task_done, axis=-1, keepdims=True)    # (..., 1)
        task_centroid = task_pos.mean(axis=-2)                          # (..., 2)
        g_in = jnp.concatenate([fleet_centroid, task_centroid, pending], axis=-1)
        g = nn.tanh(nn.Dense(self.embed_dim, name="g_enc1")(g_in))
        g = nn.tanh(nn.Dense(self.embed_dim, name="g_enc2")(g))
        c_g = jnp.broadcast_to(g[..., None, :], (*batch, N_ROBOTS, self.embed_dim))

        # ---- C_s : zone (quadrant) context per robot -------------------
        # robot_pos and task_pos here are read from the observation, which is
        # NORMALIZED to [0, 1] (divided by GRID_SIZE in get_obs). The threshold
        # for "right half" of the warehouse is therefore 0.5, NOT GRID_SIZE/2.
        half = 0.5
        r_zx = (robot_pos[..., 0] >= half).astype(jnp.float32)
        r_zy = (robot_pos[..., 1] >= half).astype(jnp.float32)
        r_zone = r_zx * 2 + r_zy                                        # (..., N_ROBOTS)
        t_zx = (task_pos[..., 0] >= half).astype(jnp.float32)
        t_zy = (task_pos[..., 1] >= half).astype(jnp.float32)
        t_zone = t_zx * 2 + t_zy                                        # (..., N_TASKS)

        same_zone_rr = (r_zone[..., :, None] == r_zone[..., None, :]).astype(jnp.float32)
        same_zone_rt = (r_zone[..., :, None] == t_zone[..., None, :]).astype(jnp.float32)
        t_active = (1.0 - task_done)                                    # (..., N_TASKS)

        n_robots_z = same_zone_rr.sum(axis=-1, keepdims=True)           # (..., N_ROBOTS, 1)
        zone_rpos_mean = jnp.einsum("...ij,...jk->...ik", same_zone_rr, robot_pos.astype(jnp.float32)) / (n_robots_z + 1e-8)

        weighted_rt = same_zone_rt * t_active[..., None, :]
        n_tasks_z = weighted_rt.sum(axis=-1, keepdims=True)             # (..., N_ROBOTS, 1)
        zone_tpos_mean = jnp.einsum("...ij,...jk->...ik", weighted_rt, task_pos.astype(jnp.float32)) / (n_tasks_z + 1e-8)

        # NOTE: robot_pos and task_pos here are ALREADY normalized to [0,1]
        # (the env's get_obs() divides by GRID_SIZE). Do NOT divide by GRID_SIZE
        # again — that would shrink to [0, 0.1] and starve the encoders of signal.
        s_in = jnp.concatenate(
            [zone_rpos_mean, zone_tpos_mean,
             n_robots_z / N_ROBOTS, n_tasks_z / N_TASKS], axis=-1
        )
        c_s = nn.tanh(nn.Dense(self.embed_dim, name="s_enc1")(s_in))
        c_s = nn.tanh(nn.Dense(self.embed_dim, name="s_enc2")(c_s))    # (..., N_ROBOTS, embed_dim)

        # ---- C_i : individual context per robot -------------------------
        # Same note: robot_pos and task_pos are already normalized.
        diffs = robot_pos[..., :, None, :] - task_pos[..., None, :, :]   # in normalized space
        dists = jnp.linalg.norm(diffs.astype(jnp.float32), axis=-1)
        dists = jnp.where(task_done[..., None, :].astype(bool), 1e6, dists)
        min_dist = jnp.min(dists, axis=-1, keepdims=True)                 # already in [0, sqrt(2)]

        i_in = jnp.concatenate(
            [robot_pos.astype(jnp.float32), min_dist], axis=-1
        )
        c_i = nn.tanh(nn.Dense(self.embed_dim, name="i_enc1")(i_in))
        c_i = nn.tanh(nn.Dense(self.embed_dim, name="i_enc2")(c_i))    # (..., N_ROBOTS, embed_dim)

        # ---- Alignment scores and coordination groups -------------------
        def cos_sim(a, b):
            an = a / (jnp.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
            bn = b / (jnp.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
            return jnp.einsum("...id,...jd->...ij", an, bn)

        sim_g = cos_sim(c_g, c_g)
        sim_s = cos_sim(c_s, c_s)
        sim_i = cos_sim(c_i, c_i)
        alpha = self.lam_g * sim_g + self.lam_s * sim_s + self.lam_i * sim_i

        eye = jnp.eye(N_ROBOTS, dtype=jnp.float32)
        coord_mask = (alpha > self.tau).astype(jnp.float32) * (1.0 - eye)  # exclude self
        group_size = coord_mask.sum(axis=-1, keepdims=True)
        group_feat = jnp.einsum("...ij,...jd->...id", coord_mask, c_i) / (group_size + 1e-8)
        has_group = (group_size > 0).astype(jnp.float32)
        group_feat = has_group * group_feat + (1.0 - has_group) * c_i

        # ---- Per-robot policy head (shared params) ----------------------
        per_robot = jnp.concatenate([c_g, c_s, c_i, group_feat], axis=-1)  # (..., N_ROBOTS, 4*embed)
        a = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="actor_h1")(per_robot))
        a = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="actor_h2")(a))
        logits = nn.Dense(N_ACTIONS, kernel_init=orthogonal(0.01),
                          bias_init=constant(0.0), name="actor_out")(a)  # (..., N_ROBOTS, N_ACTIONS)

        # ---- Centralized critic head ------------------------------------
        flat = per_robot.reshape(*batch, -1)
        v = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="critic_h1")(flat))
        v = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="critic_h2")(v))
        value = nn.Dense(1, kernel_init=orthogonal(1.0),
                         bias_init=constant(0.0), name="critic_out")(v).squeeze(-1)

        # Auxiliary diagnostic: mean group size per env
        mean_group_size = group_size.mean(axis=(-1, -2))                # (...,)

        return logits, value, mean_group_size


# ============================================================================
# PPO training
# ============================================================================
class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    group_size: jnp.ndarray
    info: dict


def make_train(config):
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // (config["NUM_STEPS"] * config["NUM_ENVS"])
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_STEPS"] * config["NUM_ENVS"] // config["NUM_MINIBATCHES"]
    )

    def linear_schedule(count):
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac

    def train(rng):
        network = HierarchicalActorCritic(
            embed_dim=config["EMBED_DIM"],
            hidden=config["HIDDEN"],
            tau=config["TAU"],
            lam_g=config["LAM_G"],
            lam_s=config["LAM_S"],
            lam_i=config["LAM_I"],
        )
        rng, _rng = jax.random.split(rng)
        params = network.init(_rng, jnp.zeros(OBS_DIM))

        tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(
                learning_rate=linear_schedule if config["ANNEAL_LR"] else config["LR"],
                eps=1e-5,
            ),
        )
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env_reset)(reset_rng)

        def _update_step(runner_state, _):
            def _env_step(runner_state, _):
                train_state, env_state, last_obs, rng = runner_state
                rng, _rng = jax.random.split(rng)

                logits, value, gsize = network.apply(train_state.params, last_obs)
                pi = distrax.Categorical(logits=logits)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action).sum(axis=-1)

                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv_n, env_state_n, reward, done, info = jax.vmap(env_step)(
                    rng_step, env_state, action
                )
                transition = Transition(
                    done, action, value, reward, log_prob, last_obs, gsize, info
                )
                return (train_state, env_state_n, obsv_n, rng), transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )

            train_state, env_state, last_obs, rng = runner_state
            _, last_val, _ = network.apply(train_state.params, last_obs)

            def _gae(traj_batch, last_val):
                def _step(carry, transition):
                    gae, next_value = carry
                    delta = (
                        transition.reward
                        + config["GAMMA"] * next_value * (1 - transition.done)
                        - transition.value
                    )
                    gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - transition.done) * gae
                    return (gae, transition.value), gae

                _, advantages = jax.lax.scan(
                    _step,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _gae(traj_batch, last_val)

            def _update_epoch(update_state, _):
                def _update_minibatch(train_state, batch):
                    traj_mb, adv_mb, tgt_mb = batch

                    def _loss(params, traj_mb, gae, tgt):
                        logits, value, _ = network.apply(params, traj_mb.obs)
                        pi = distrax.Categorical(logits=logits)
                        log_prob = pi.log_prob(traj_mb.action).sum(axis=-1)

                        v_clipped = traj_mb.value + (value - traj_mb.value).clip(
                            -config["CLIP_EPS"], config["CLIP_EPS"]
                        )
                        v_loss = 0.5 * jnp.maximum(
                            (value - tgt) ** 2, (v_clipped - tgt) ** 2
                        ).mean()

                        ratio = jnp.exp(log_prob - traj_mb.log_prob)
                        gae_n = (gae - gae.mean()) / (gae.std() + 1e-8)
                        a_loss = -jnp.minimum(
                            ratio * gae_n,
                            jnp.clip(ratio, 1 - config["CLIP_EPS"], 1 + config["CLIP_EPS"]) * gae_n,
                        ).mean()

                        entropy = pi.entropy().sum(axis=-1).mean()
                        return (
                            a_loss + config["VF_COEF"] * v_loss - config["ENT_COEF"] * entropy,
                            (a_loss, v_loss, entropy),
                        )

                    grad_fn = jax.value_and_grad(_loss, has_aux=True)
                    (loss, aux), grads = grad_fn(
                        train_state.params, traj_mb, adv_mb, tgt_mb
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, (loss, aux)

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]
                perm = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree.map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )
                shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=0), batch)
                mbs = jax.tree.map(
                    lambda x: x.reshape((config["NUM_MINIBATCHES"], -1) + x.shape[1:]),
                    shuffled,
                )
                train_state, _ = jax.lax.scan(_update_minibatch, train_state, mbs)
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, None

            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, _ = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            rng = update_state[-1]

            term_mask = traj_batch.info["returned_episode"]
            n_terminations = term_mask.sum() + 1e-8
            metric = {
                "returns": traj_batch.reward.sum(axis=0).mean(),
                "task_completion": traj_batch.info["task_completion_rate"].mean(),
                "collisions_per_step": traj_batch.info["n_collisions"].mean(),
                "mean_group_size": traj_batch.group_size.mean(),
                "all_tasks_done_rate": (traj_batch.info["all_tasks_done"] * term_mask).sum() / n_terminations,
                "deadline_failure_rate": (traj_batch.info["deadline_failure"] * term_mask).sum() / n_terminations,
                "n_episode_ends_per_update": term_mask.sum(),
            }
            runner_state = (train_state, env_state, last_obs, rng)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, _rng)
        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metrics}

    return train


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_timesteps", type=int, default=1_000_000)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--num_steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--embed_dim", type=int, default=32)
    parser.add_argument("--tau", type=float, default=0.65,
                        help="Alignment threshold for forming coordination groups")
    parser.add_argument("--lam_g", type=float, default=1.0 / 3.0)
    parser.add_argument("--lam_s", type=float, default=1.0 / 3.0)
    parser.add_argument("--lam_i", type=float, default=1.0 / 3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./results/exp1")
    args = parser.parse_args()

    config = {
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "NUM_ENVS": args.num_envs,
        "NUM_STEPS": args.num_steps,
        "LR": args.lr,
        "HIDDEN": args.hidden,
        "EMBED_DIM": args.embed_dim,
        "TAU": args.tau,
        "LAM_G": args.lam_g,
        "LAM_S": args.lam_s,
        "LAM_I": args.lam_i,
        "NUM_MINIBATCHES": 4,
        "UPDATE_EPOCHS": 4,
        "CLIP_EPS": 0.2,
        "GAMMA": 0.99,
        "GAE_LAMBDA": 0.95,
        "ENT_COEF": 0.01,
        "VF_COEF": 0.5,
        "MAX_GRAD_NORM": 0.5,
        "ANNEAL_LR": True,
    }

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("Experiment 1: Hierarchical Contextual Alignment (no privacy)")
    print("=" * 70)
    print(f"Env:           {N_ROBOTS} robots, {N_TASKS} tasks, {GRID_SIZE}x{GRID_SIZE} grid")
    print(f"Total steps:   {config['TOTAL_TIMESTEPS']:,}")
    print(f"Parallel envs: {config['NUM_ENVS']}  |  steps/env: {config['NUM_STEPS']}")
    print(f"Alignment:     tau={config['TAU']}  |  lam_g={config['LAM_G']:.3f}  "
          f"lam_s={config['LAM_S']:.3f}  lam_i={config['LAM_I']:.3f}")
    print(f"JAX backend:   {jax.default_backend()}  |  devices: {jax.devices()}")
    print()

    with open(os.path.join(args.output_dir, "config.txt"), "w") as f:
        for k, v in config.items():
            f.write(f"{k}={v}\n")
        f.write(f"seed={args.seed}\n")

    rng = jax.random.PRNGKey(args.seed)
    train_jit = jax.jit(make_train(config))

    print("Compiling + training (first call includes JIT compilation)...")
    t0 = time.time()
    out = jax.block_until_ready(train_jit(rng))
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s  ({config['TOTAL_TIMESTEPS']/elapsed:,.0f} steps/sec)")

    metrics = jax.tree.map(np.asarray, out["metrics"])
    np.savez(
        os.path.join(args.output_dir, "metrics.npz"),
        returns=metrics["returns"],
        task_completion=metrics["task_completion"],
        collisions_per_step=metrics["collisions_per_step"],
        mean_group_size=metrics["mean_group_size"],
        all_tasks_done_rate=metrics["all_tasks_done_rate"],
        deadline_failure_rate=metrics["deadline_failure_rate"],
        n_episode_ends_per_update=metrics["n_episode_ends_per_update"],
    )

    n_final = max(1, len(metrics["returns"]) // 10)
    print()
    print(f"Final 10% of training ({n_final} updates):")
    print(f"  Mean episode return:        {metrics['returns'][-n_final:].mean():.3f}")
    print(f"  Mean task completion:       {metrics['task_completion'][-n_final:].mean():.3f}")
    print(f"  Mean collisions/step:       {metrics['collisions_per_step'][-n_final:].mean():.3f}")
    print(f"  Mean group size:            {metrics['mean_group_size'][-n_final:].mean():.3f}")
    print(f"  All-tasks-done rate:        {metrics['all_tasks_done_rate'][-n_final:].mean():.3f}")
    print(f"  Deadline-failure rate:      {metrics['deadline_failure_rate'][-n_final:].mean():.3f}")
    print(f"  Episode ends per update:    {metrics['n_episode_ends_per_update'][-n_final:].mean():.1f}")

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 5, figsize=(24, 4))
        axes[0].plot(metrics["returns"]); axes[0].set_title("Return"); axes[0].set_xlabel("Update")
        axes[0].grid(alpha=0.3)
        axes[1].plot(metrics["task_completion"]); axes[1].set_title("Task completion rate")
        axes[1].set_xlabel("Update"); axes[1].set_ylim(0, 1); axes[1].grid(alpha=0.3)
        axes[2].plot(metrics["collisions_per_step"]); axes[2].set_title("Collisions / step")
        axes[2].set_xlabel("Update"); axes[2].grid(alpha=0.3)
        axes[3].plot(metrics["mean_group_size"]); axes[3].set_title(f"Mean group size  (tau={config['TAU']})")
        axes[3].set_xlabel("Update"); axes[3].grid(alpha=0.3)
        axes[4].plot(metrics["all_tasks_done_rate"], label="all tasks done", color="tab:green")
        axes[4].plot(metrics["deadline_failure_rate"], label="deadline failure", color="tab:red")
        axes[4].set_title("Termination cause"); axes[4].set_xlabel("Update")
        axes[4].set_ylim(0, 1); axes[4].grid(alpha=0.3); axes[4].legend(fontsize=8)
        fig.suptitle("Experiment 1 — Hierarchical Alignment (no privacy)", fontsize=13)
        plt.tight_layout()
        out_path = os.path.join(args.output_dir, "training_curves.png")
        plt.savefig(out_path, dpi=120)
        print(f"\nPlot:    {out_path}")
    except ImportError:
        print("(matplotlib not installed — skipping plot)")

    print(f"Metrics: {args.output_dir}/metrics.npz")
    print()


if __name__ == "__main__":
    main()
