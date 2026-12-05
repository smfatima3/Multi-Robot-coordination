"""
Experiment 2: Fixed-sigma differential privacy on hierarchical alignment.

Paper 1, Sub-experiment 2.

Same environment and network as Experiment 1, with one change: Gaussian noise
N(0, sigma^2) is added to the RAW INPUTS of each layer's encoder
(C_g, C_s, C_i) before encoding. Noise is sampled fresh on every forward pass
(both during rollout and during PPO updates) — this is the standard DP-MARL
setup where private data is accessed under a noisy mechanism every time.

Locked from prior experiments:
    tau = 0.95
    lam_g = lam_s = lam_i = 1/3
    All other PPO hyperparameters from Exp 1.

The only experimental variable here is `sigma`. Run a sweep over sigma values
to characterize the privacy-utility trade-off.

Privacy semantics (per-step):
    Assuming each layer's raw input has L2-sensitivity Delta = 1 (inputs are
    normalized to [0, 1] components), Gaussian noise with multiplier sigma
    satisfies (epsilon_step, delta=1e-5)-DP per access, with
        epsilon_step ≈ sqrt(2 ln(1.25/delta)) / sigma ≈ 4.85 / sigma.
    Composition over training is NOT reported here — that analysis is the
    subject of later experiments (Paper 4 trilemma characterization).

Run:
    python experiment_2_fixed_dp.py --sigma 0.0      # no-noise sanity check (= Exp 1)
    python experiment_2_fixed_dp.py --sigma 0.1
    python experiment_2_fixed_dp.py --sigma 0.5
    python experiment_2_fixed_dp.py --sigma 1.0
    python experiment_2_fixed_dp.py --sigma 2.0
    python experiment_2_fixed_dp.py --sigma 5.0

Outputs (saved to ./results/exp2_sigma_<sigma>/):
    metrics.npz         - per-update arrays
    training_curves.png - 4-panel plot
    config.txt          - hyperparameters used + per-step privacy summary
"""

import argparse
import math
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
# Environment constants  (identical to Exp 0 and Exp 1)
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
# Warehouse environment  (identical to Exp 1)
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
# Hierarchical actor-critic with Gaussian DP noise on raw context inputs
# ============================================================================
class HierarchicalDPActorCritic(nn.Module):
    """Same architecture as Exp 1's HierarchicalActorCritic, with one
    additional step: Gaussian N(0, sigma^2) is added to the RAW INPUTS of
    each layer's encoder (g_in, s_in, i_in) before the Dense encoder layers
    process them.

    Fresh noise is sampled on every forward pass via Flax's 'noise' RNG
    stream — caller must pass `rngs={'noise': key}` to apply().
    """

    embed_dim: int = 32
    hidden: int = 64
    tau: float = 0.95
    lam_g: float = 1.0 / 3.0
    lam_s: float = 1.0 / 3.0
    lam_i: float = 1.0 / 3.0
    sigma_g: float = 0.0
    sigma_s: float = 0.0
    sigma_i: float = 0.0

    @nn.compact
    def __call__(self, x):
        batch = x.shape[:-1]

        robot_pos = x[..., : N_ROBOTS * 2].reshape(*batch, N_ROBOTS, 2)
        task_pos = x[..., N_ROBOTS * 2 : N_ROBOTS * 2 + N_TASKS * 2].reshape(
            *batch, N_TASKS, 2
        )
        task_done = x[..., -N_TASKS:]

        # ---- C_g : global raw input (shared across robots) ---------------
        fleet_centroid = robot_pos.mean(axis=-2)
        pending = jnp.mean(1.0 - task_done, axis=-1, keepdims=True)
        task_centroid = task_pos.mean(axis=-2)
        g_in = jnp.concatenate(
            [fleet_centroid, task_centroid, pending], axis=-1
        )

        # DP noise on raw global input
        if self.sigma_g > 0.0:
            noise_g_key = self.make_rng("noise")
            g_in = g_in + self.sigma_g * jax.random.normal(noise_g_key, g_in.shape)

        g = nn.tanh(nn.Dense(self.embed_dim, name="g_enc1")(g_in))
        g = nn.tanh(nn.Dense(self.embed_dim, name="g_enc2")(g))
        c_g = jnp.broadcast_to(g[..., None, :], (*batch, N_ROBOTS, self.embed_dim))

        # ---- C_s : zone (quadrant) raw input per robot -------------------
        # NOTE: robot_pos and task_pos are read from the observation, which
        # is NORMALIZED to [0, 1] (positions divided by GRID_SIZE in
        # get_obs). The "right-half" threshold is therefore 0.5, NOT
        # GRID_SIZE/2 = 5.0. Earlier versions used the wrong threshold,
        # placing all positions in zone 0 and collapsing c_s to a fleet
        # average. This fix restores genuine 3-layer spatial hierarchy.
        half = 0.5
        r_zx = (robot_pos[..., 0] >= half).astype(jnp.float32)
        r_zy = (robot_pos[..., 1] >= half).astype(jnp.float32)
        r_zone = r_zx * 2 + r_zy
        t_zx = (task_pos[..., 0] >= half).astype(jnp.float32)
        t_zy = (task_pos[..., 1] >= half).astype(jnp.float32)
        t_zone = t_zx * 2 + t_zy

        same_zone_rr = (r_zone[..., :, None] == r_zone[..., None, :]).astype(
            jnp.float32
        )
        same_zone_rt = (r_zone[..., :, None] == t_zone[..., None, :]).astype(
            jnp.float32
        )
        t_active = 1.0 - task_done

        n_robots_z = same_zone_rr.sum(axis=-1, keepdims=True)
        zone_rpos_mean = jnp.einsum(
            "...ij,...jk->...ik", same_zone_rr, robot_pos.astype(jnp.float32)
        ) / (n_robots_z + 1e-8)

        weighted_rt = same_zone_rt * t_active[..., None, :]
        n_tasks_z = weighted_rt.sum(axis=-1, keepdims=True)
        zone_tpos_mean = jnp.einsum(
            "...ij,...jk->...ik", weighted_rt, task_pos.astype(jnp.float32)
        ) / (n_tasks_z + 1e-8)

        s_in = jnp.concatenate(
            [
                zone_rpos_mean / GRID_SIZE,
                zone_tpos_mean / GRID_SIZE,
                n_robots_z / N_ROBOTS,
                n_tasks_z / N_TASKS,
            ],
            axis=-1,
        )

        # DP noise on raw zone input
        if self.sigma_s > 0.0:
            noise_s_key = self.make_rng("noise")
            s_in = s_in + self.sigma_s * jax.random.normal(noise_s_key, s_in.shape)

        c_s = nn.tanh(nn.Dense(self.embed_dim, name="s_enc1")(s_in))
        c_s = nn.tanh(nn.Dense(self.embed_dim, name="s_enc2")(c_s))

        # ---- C_i : individual raw input per robot ------------------------
        diffs_rt = robot_pos[..., :, None, :] - task_pos[..., None, :, :]
        dists = jnp.linalg.norm(diffs_rt.astype(jnp.float32), axis=-1)
        dists = jnp.where(task_done[..., None, :].astype(bool), 1e6, dists)
        min_dist = jnp.min(dists, axis=-1, keepdims=True) / GRID_SIZE

        i_in = jnp.concatenate(
            [robot_pos.astype(jnp.float32) / GRID_SIZE, min_dist], axis=-1
        )

        # DP noise on raw individual input
        if self.sigma_i > 0.0:
            noise_i_key = self.make_rng("noise")
            i_in = i_in + self.sigma_i * jax.random.normal(noise_i_key, i_in.shape)

        c_i = nn.tanh(nn.Dense(self.embed_dim, name="i_enc1")(i_in))
        c_i = nn.tanh(nn.Dense(self.embed_dim, name="i_enc2")(c_i))

        # ---- Alignment scores and coordination groups --------------------
        def cos_sim(a, b):
            an = a / (jnp.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
            bn = b / (jnp.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
            return jnp.einsum("...id,...jd->...ij", an, bn)

        sim_g = cos_sim(c_g, c_g)
        sim_s = cos_sim(c_s, c_s)
        sim_i = cos_sim(c_i, c_i)
        alpha = self.lam_g * sim_g + self.lam_s * sim_s + self.lam_i * sim_i

        eye = jnp.eye(N_ROBOTS, dtype=jnp.float32)
        coord_mask = (alpha > self.tau).astype(jnp.float32) * (1.0 - eye)
        group_size = coord_mask.sum(axis=-1, keepdims=True)
        group_feat = jnp.einsum("...ij,...jd->...id", coord_mask, c_i) / (
            group_size + 1e-8
        )
        has_group = (group_size > 0).astype(jnp.float32)
        group_feat = has_group * group_feat + (1.0 - has_group) * c_i

        # ---- Per-robot policy head (shared params) -----------------------
        per_robot = jnp.concatenate([c_g, c_s, c_i, group_feat], axis=-1)
        a = nn.tanh(
            nn.Dense(
                self.hidden,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="actor_h1",
            )(per_robot)
        )
        a = nn.tanh(
            nn.Dense(
                self.hidden,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="actor_h2",
            )(a)
        )
        logits = nn.Dense(
            N_ACTIONS,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            name="actor_out",
        )(a)

        # ---- Centralized critic head -------------------------------------
        flat = per_robot.reshape(*batch, -1)
        v = nn.tanh(
            nn.Dense(
                self.hidden,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="critic_h1",
            )(flat)
        )
        v = nn.tanh(
            nn.Dense(
                self.hidden,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="critic_h2",
            )(v)
        )
        value = nn.Dense(
            1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="critic_out"
        )(v).squeeze(-1)

        mean_group_size = group_size.mean(axis=(-1, -2))
        return logits, value, mean_group_size


# ============================================================================
# Privacy accounting (per-step Gaussian DP, conservative Delta=1 assumption)
# ============================================================================
def per_step_epsilon(sigma: float, delta: float = 1e-5, sensitivity: float = 1.0):
    """Per-query (epsilon, delta)-DP guarantee of the Gaussian mechanism with
    L2-sensitivity `sensitivity` and noise std `sigma`. Returns inf if no noise."""
    if sigma <= 0:
        return float("inf")
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / sigma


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
        network = HierarchicalDPActorCritic(
            embed_dim=config["EMBED_DIM"],
            hidden=config["HIDDEN"],
            tau=config["TAU"],
            lam_g=config["LAM_G"],
            lam_s=config["LAM_S"],
            lam_i=config["LAM_I"],
            sigma_g=config["SIGMA_G"],
            sigma_s=config["SIGMA_S"],
            sigma_i=config["SIGMA_I"],
        )
        rng, init_key, init_noise_key = jax.random.split(rng, 3)
        params = network.init(
            {"params": init_key, "noise": init_noise_key}, jnp.zeros(OBS_DIM)
        )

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
                rng, act_key, noise_key, step_key = jax.random.split(rng, 4)

                logits, value, gsize = network.apply(
                    train_state.params, last_obs, rngs={"noise": noise_key}
                )
                pi = distrax.Categorical(logits=logits)
                action = pi.sample(seed=act_key)
                log_prob = pi.log_prob(action).sum(axis=-1)

                rng_step = jax.random.split(step_key, config["NUM_ENVS"])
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
            rng, last_noise_key = jax.random.split(rng)
            _, last_val, _ = network.apply(
                train_state.params, last_obs, rngs={"noise": last_noise_key}
            )

            def _gae(traj_batch, last_val):
                def _step(carry, transition):
                    gae, next_value = carry
                    delta = (
                        transition.reward
                        + config["GAMMA"] * next_value * (1 - transition.done)
                        - transition.value
                    )
                    gae = (
                        delta
                        + config["GAMMA"]
                        * config["GAE_LAMBDA"]
                        * (1 - transition.done)
                        * gae
                    )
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
                def _update_minibatch(carry, batch):
                    train_state, rng = carry
                    traj_mb, adv_mb, tgt_mb = batch

                    def _loss(params, traj_mb, gae, tgt, noise_key):
                        logits, value, _ = network.apply(
                            params, traj_mb.obs, rngs={"noise": noise_key}
                        )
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
                            jnp.clip(
                                ratio,
                                1 - config["CLIP_EPS"],
                                1 + config["CLIP_EPS"],
                            )
                            * gae_n,
                        ).mean()

                        entropy = pi.entropy().sum(axis=-1).mean()
                        return (
                            a_loss
                            + config["VF_COEF"] * v_loss
                            - config["ENT_COEF"] * entropy,
                            (a_loss, v_loss, entropy),
                        )

                    rng, noise_key = jax.random.split(rng)
                    grad_fn = jax.value_and_grad(_loss, has_aux=True)
                    (loss, aux), grads = grad_fn(
                        train_state.params, traj_mb, adv_mb, tgt_mb, noise_key
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    return (train_state, rng), (loss, aux)

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, perm_key = jax.random.split(rng)
                batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]
                perm = jax.random.permutation(perm_key, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree.map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )
                shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=0), batch)
                mbs = jax.tree.map(
                    lambda x: x.reshape(
                        (config["NUM_MINIBATCHES"], -1) + x.shape[1:]
                    ),
                    shuffled,
                )
                (train_state, rng), _ = jax.lax.scan(
                    _update_minibatch, (train_state, rng), mbs
                )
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
    parser.add_argument("--sigma", type=float, default=1.0,
                        help="Noise std for ALL layers (sets sigma_g=sigma_s=sigma_i).")
    parser.add_argument("--sigma_g", type=float, default=None,
                        help="Override sigma for global layer.")
    parser.add_argument("--sigma_s", type=float, default=None,
                        help="Override sigma for zone layer.")
    parser.add_argument("--sigma_i", type=float, default=None,
                        help="Override sigma for individual layer.")
    parser.add_argument("--total_timesteps", type=int, default=2_000_000)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--num_steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--embed_dim", type=int, default=32)
    parser.add_argument("--tau", type=float, default=0.95,
                        help="Locked from verify_tau.py.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    sg = args.sigma_g if args.sigma_g is not None else args.sigma
    ss = args.sigma_s if args.sigma_s is not None else args.sigma
    si = args.sigma_i if args.sigma_i is not None else args.sigma

    if args.output_dir is None:
        args.output_dir = f"./results/exp2_sigma_{args.sigma:.2f}"

    config = {
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "NUM_ENVS": args.num_envs,
        "NUM_STEPS": args.num_steps,
        "LR": args.lr,
        "HIDDEN": args.hidden,
        "EMBED_DIM": args.embed_dim,
        "TAU": args.tau,
        "LAM_G": 1.0 / 3.0,
        "LAM_S": 1.0 / 3.0,
        "LAM_I": 1.0 / 3.0,
        "SIGMA_G": sg,
        "SIGMA_S": ss,
        "SIGMA_I": si,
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

    eps_step_g = per_step_epsilon(sg)
    eps_step_s = per_step_epsilon(ss)
    eps_step_i = per_step_epsilon(si)

    print("=" * 72)
    print("Experiment 2: Fixed-sigma DP on hierarchical alignment")
    print("=" * 72)
    print(f"Env:           {N_ROBOTS} robots, {N_TASKS} tasks, {GRID_SIZE}x{GRID_SIZE} grid")
    print(f"Total steps:   {config['TOTAL_TIMESTEPS']:,}")
    print(f"Parallel envs: {config['NUM_ENVS']}  |  steps/env: {config['NUM_STEPS']}")
    print(f"Locked:        tau={config['TAU']}  lam_g={config['LAM_G']:.3f}  "
          f"lam_s={config['LAM_S']:.3f}  lam_i={config['LAM_I']:.3f}")
    print(f"DP noise:      sigma_g={sg}  sigma_s={ss}  sigma_i={si}")
    print(f"Per-step DP    (Delta=1, delta=1e-5):")
    print(f"  layer g:     epsilon_step = {eps_step_g:8.3f}")
    print(f"  layer s:     epsilon_step = {eps_step_s:8.3f}")
    print(f"  layer i:     epsilon_step = {eps_step_i:8.3f}")
    print(f"  (cumulative epsilon over training is NOT reported here; deferred to Paper 4.)")
    print(f"JAX backend:   {jax.default_backend()}  |  devices: {jax.devices()}")
    print()

    with open(os.path.join(args.output_dir, "config.txt"), "w") as f:
        for k, v in config.items():
            f.write(f"{k}={v}\n")
        f.write(f"seed={args.seed}\n")
        f.write(f"per_step_epsilon_g={eps_step_g}\n")
        f.write(f"per_step_epsilon_s={eps_step_s}\n")
        f.write(f"per_step_epsilon_i={eps_step_i}\n")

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
        sigma_g=sg, sigma_s=ss, sigma_i=si,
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
        axes[3].plot(metrics["mean_group_size"]); axes[3].set_title(
            f"Mean group size  (tau={config['TAU']})"
        )
        axes[3].set_xlabel("Update"); axes[3].grid(alpha=0.3)
        axes[4].plot(metrics["all_tasks_done_rate"], label="all tasks done", color="tab:green")
        axes[4].plot(metrics["deadline_failure_rate"], label="deadline failure", color="tab:red")
        axes[4].set_title("Termination cause"); axes[4].set_xlabel("Update")
        axes[4].set_ylim(0, 1); axes[4].grid(alpha=0.3); axes[4].legend(fontsize=8)
        fig.suptitle(
            f"Experiment 2 — Hierarchical alignment + fixed DP  "
            f"(sigma_g={sg}, sigma_s={ss}, sigma_i={si})",
            fontsize=12,
        )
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
