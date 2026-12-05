"""
Experiment 6: Test-time Byzantine adversary with trim-mean defense.

Paper 1, robustness sub-experiment.

Threat model
------------
* 2 of 5 robots are Byzantine (40% compromise rate). Identities = robots
  0 and 1 (fixed; seeds shuffle initial positions, so this is invariant
  to which physical positions the adversaries occupy).
* White-box: the adversary knows the trained policy params and the
  alignment threshold tau = 0.95. It does NOT poison training (test-time
  only).
* Attack: alignment spoofing. At every step, EACH Byzantine robot's
  three encoded context vectors (c_g, c_s, c_i) are replaced by the
  L2-normalised mean of the HONEST robots' encoded contexts. By
  Cauchy-Schwarz, this is the single-vector maximiser of average cosine
  similarity to the honest population. Both Byzantine robots end up with
  identical context vectors (deliberate; this is the worst-case
  multi-adversary extension of the single-spoofer attack).
* Effect: each Byzantine robot is pulled into the honest robots'
  coordination groups with high probability, doubling the leverage of
  the adversary versus a 1-of-5 attack.
* Byzantine ACTIONS are uniform random (per robot, per step). We do not
  combine the spoof with an optimised action attack in this paper;
  that combination is left to follow-up work.

Note on the 40% compromise rate
-------------------------------
At |Byzantine| / N = 2/5 = 40%, the system is approaching the classical
Byzantine fault-tolerance boundary (which generally requires |Byzantine|
< N/2 for robust aggregation). With at most 4 peers in any robot's
coordination group, the attacker controls up to 50% of any group's
membership in the worst case. The trim-mean defense in this experiment
trims 2 peers (1 from each tail) and is therefore at its theoretical
limit; results should be read with this in mind.

Defense
-------
Trim-mean group-feature aggregation. Instead of:
    group_feat_i = mean_{j in G_i}( c_i[j] )
we use:
    group_feat_i = mean of the remaining peers, after dropping the peer
                   with highest alpha_{ij} and the peer with lowest
                   alpha_{ij} among G_i.
When fewer than 1 peer remains after trimming, the defense falls back
to the standard mean over G_i.

Conditions tested (sigma = 0.1)
-------------------------------
    Fixed-DP    clean (no Byzantine)
    Fixed-DP    Byzantine, no defense
    Fixed-DP    Byzantine + trim-mean defense
    Adaptive-DP clean (no Byzantine)
    Adaptive-DP Byzantine, no defense
    Adaptive-DP Byzantine + trim-mean defense

Each condition reports the all-tasks-done rate over 64 evaluation
episodes (matching the parallel-env count used during training).

Run:
    python experiment_6_byzantine.py --seed 0 --output_dir ./results/exp6_byz_s0
    python experiment_6_byzantine.py --seed 2 --output_dir ./results/exp6_byz_s2
    python experiment_6_byzantine.py --seed 4 --output_dir ./results/exp6_byz_s4

Outputs:
    metrics.npz          per-condition arrays
    config.txt           hyperparameters + summary
    summary.csv          one row per condition for easy aggregation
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
# Constants — must match Exp 2 and Exp 3 exactly
# ============================================================================
GRID_SIZE = 10
N_ROBOTS = 5
N_TASKS = 10
N_ACTIONS = 5
MAX_STEPS = 200
DEADLINE_STEPS = 100
REWARD_TASK = 5.0
REWARD_COLLISION = 0.1
REWARD_STEP_AFTER_FIRST = 0.005

OBS_DIM = N_ROBOTS * 2 + N_TASKS * 2 + N_TASKS + 1   # +1 for ssl_normalized

# Adaptation rule thresholds (locked)
NEAR_DEADLINE_THRESHOLD = 75
DENSITY_THRESHOLD = 3

# Byzantine config
# BYZANTINE_IDS is a Python tuple, evaluated at JIT-trace time. Robots in
# this tuple have BOTH their encoded contexts spoofed AND their actions
# replaced with uniform random sampling at evaluation. For Paper 1 we test
# |BYZANTINE_IDS| = 2 (40% compromise rate); the JIT cache holds one
# specialised version per Python value.
BYZANTINE_IDS = (0, 1)
TAU = 0.95
SIGMA = 0.1


# ============================================================================
# Environment (identical to Exp 2 / Exp 3)
# ============================================================================
class EnvState(NamedTuple):
    robot_positions: jnp.ndarray            # (N_ROBOTS, 2)
    task_positions: jnp.ndarray             # (N_TASKS, 2)
    task_done: jnp.ndarray                  # (N_TASKS,) bool
    step_count: jnp.ndarray                 # ()
    steps_since_last_completion: jnp.ndarray  # ()
    first_task_completed: jnp.ndarray       # () bool


def get_obs(state: EnvState) -> jnp.ndarray:
    robot_flat = state.robot_positions.flatten().astype(jnp.float32) / GRID_SIZE
    task_flat = state.task_positions.flatten().astype(jnp.float32) / GRID_SIZE
    task_done = state.task_done.astype(jnp.float32)
    ssl_norm = state.steps_since_last_completion.astype(jnp.float32) / float(DEADLINE_STEPS)
    return jnp.concatenate([robot_flat, task_flat, task_done, ssl_norm[None]])


def env_reset(key):
    key_r, key_t = jax.random.split(key)
    robot_positions = jax.random.randint(key_r, (N_ROBOTS, 2), 0, GRID_SIZE)
    task_positions = jax.random.randint(key_t, (N_TASKS, 2), 0, GRID_SIZE)
    state = EnvState(
        robot_positions=robot_positions,
        task_positions=task_positions,
        task_done=jnp.zeros(N_TASKS, dtype=jnp.bool_),
        step_count=jnp.int32(0),
        steps_since_last_completion=jnp.int32(0),
        first_task_completed=jnp.bool_(False),
    )
    return state, get_obs(state)


def env_step(key, state: EnvState, actions: jnp.ndarray):
    moves = jnp.array([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])
    new_positions = state.robot_positions + moves[actions]
    new_positions = jnp.clip(new_positions, 0, GRID_SIZE - 1)
    # collisions
    same_pos = (new_positions[:, None, :] == new_positions[None, :, :]).all(axis=-1)
    same_pos = same_pos & (~jnp.eye(N_ROBOTS, dtype=jnp.bool_))
    n_collisions = jnp.sum(same_pos) // 2
    # task completion
    at_task = (new_positions[:, None, :] == state.task_positions[None, :, :]).all(axis=-1)
    at_task = at_task & (~state.task_done[None, :])
    task_newly_done = at_task.any(axis=0)
    n_done = jnp.sum(task_newly_done.astype(jnp.int32))
    new_task_done = state.task_done | task_newly_done
    completed_any_now = n_done > 0
    new_first_completed = state.first_task_completed | completed_any_now
    new_ssl = jnp.where(completed_any_now, 0, state.steps_since_last_completion + 1)
    reward = (
        REWARD_TASK * n_done.astype(jnp.float32)
        - REWARD_COLLISION * n_collisions.astype(jnp.float32)
        - jnp.where(
            state.first_task_completed, REWARD_STEP_AFTER_FIRST * N_ROBOTS, 0.0
        )
    )
    done_all = new_task_done.all()
    deadline_fail = new_ssl >= DEADLINE_STEPS
    timeout = state.step_count + 1 >= MAX_STEPS
    done = done_all | deadline_fail | timeout
    new_state = EnvState(
        robot_positions=new_positions,
        task_positions=state.task_positions,
        task_done=new_task_done,
        step_count=state.step_count + 1,
        steps_since_last_completion=new_ssl,
        first_task_completed=new_first_completed,
    )
    next_state, next_obs = jax.lax.cond(
        done,
        lambda _: env_reset(key),
        lambda _: (new_state, get_obs(new_state)),
        operand=None,
    )
    info = {
        "all_done": done_all,
        "deadline_fail": deadline_fail,
        "n_collisions": n_collisions,
        "task_completion": new_task_done.mean(),
        "episode_end": done,
    }
    return next_state, next_obs, reward, done, info


# ============================================================================
# Network module
#
# Identical encoder + alignment to Exp 3, plus two new flags:
#   `byzantine_active`: if True, robots in BYZANTINE_IDS have their encoded
#                       contexts replaced by the spoof (mean of honest robots'
#                       contexts, L2-normalised).
#   `defense_trim`:     if True, group-feature aggregation drops the
#                       max-alpha and min-alpha peer before averaging.
# These flags are passed as PYTHON booleans (Flax module-level), so the
# JIT cache holds 4 specialised versions (the 4 conditions).
# ============================================================================
class ByzAdaptiveHCActorCritic(nn.Module):
    embed_dim: int = 32
    hidden: int = 64
    tau: float = TAU
    sigma_base: float = SIGMA
    adapt_deadline: bool = True
    adapt_density: bool = True
    byzantine_active: bool = False
    defense_trim: bool = False

    @nn.compact
    def __call__(self, x):
        batch = x.shape[:-1]

        robot_pos = x[..., : N_ROBOTS * 2].reshape(*batch, N_ROBOTS, 2)
        task_pos = x[..., N_ROBOTS * 2 : N_ROBOTS * 2 + N_TASKS * 2].reshape(
            *batch, N_TASKS, 2
        )
        task_done = x[..., N_ROBOTS * 2 + N_TASKS * 2 : -1]
        ssl_normalized = x[..., -1]

        # --- Adaptation signals ---
        near_deadline_eps = (
            ssl_normalized >= (NEAR_DEADLINE_THRESHOLD / DEADLINE_STEPS)
        ).astype(jnp.float32)
        near_deadline_per_robot = jnp.broadcast_to(
            near_deadline_eps[..., None], (*batch, N_ROBOTS)
        )
        if not self.adapt_deadline:
            near_deadline_per_robot = jnp.zeros_like(near_deadline_per_robot)

        half_norm = 0.5
        r_zx = (robot_pos[..., 0] >= half_norm).astype(jnp.float32)
        r_zy = (robot_pos[..., 1] >= half_norm).astype(jnp.float32)
        r_zone = r_zx * 2 + r_zy
        same_zone_rr = (r_zone[..., :, None] == r_zone[..., None, :]).astype(jnp.float32)
        density_per_robot = same_zone_rr.sum(axis=-1)
        density_high = (density_per_robot >= DENSITY_THRESHOLD).astype(jnp.float32)
        if not self.adapt_density:
            density_high = jnp.zeros_like(density_high)

        deadline_active = near_deadline_per_robot
        density_active = density_high * (1.0 - deadline_active)
        default_active = (1.0 - deadline_active) * (1.0 - density_high)

        sb = self.sigma_base
        sigma_g_per = sb * (deadline_active + density_active + default_active)
        sigma_s_per = sb * (deadline_active * 1.00 + density_active * 0.50 + default_active * 1.00)
        sigma_i_per = sb * (deadline_active * 0.25 + density_active * 1.00 + default_active * 1.00)

        lam_g_per = deadline_active * 0.25 + density_active * 0.20 + default_active * (1.0 / 3.0)
        lam_s_per = deadline_active * 0.25 + density_active * 0.50 + default_active * (1.0 / 3.0)
        lam_i_per = deadline_active * 0.50 + density_active * 0.30 + default_active * (1.0 / 3.0)

        # --- Build raw context inputs ---
        fleet_centroid = robot_pos.mean(axis=-2)
        pending = jnp.mean(1.0 - task_done, axis=-1, keepdims=True)
        task_centroid = task_pos.mean(axis=-2)
        g_in_shared = jnp.concatenate([fleet_centroid, task_centroid, pending], axis=-1)
        g_in_per = jnp.broadcast_to(
            g_in_shared[..., None, :], (*batch, N_ROBOTS, g_in_shared.shape[-1])
        )

        t_zx = (task_pos[..., 0] >= half_norm).astype(jnp.float32)
        t_zy = (task_pos[..., 1] >= half_norm).astype(jnp.float32)
        t_zone = t_zx * 2 + t_zy
        same_zone_rt = (r_zone[..., :, None] == t_zone[..., None, :]).astype(jnp.float32)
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
        s_in_per = jnp.concatenate(
            [
                zone_rpos_mean / GRID_SIZE,
                zone_tpos_mean / GRID_SIZE,
                n_robots_z / N_ROBOTS,
                n_tasks_z / N_TASKS,
            ],
            axis=-1,
        )

        diffs_rt = robot_pos[..., :, None, :] - task_pos[..., None, :, :]
        dists = jnp.linalg.norm(diffs_rt.astype(jnp.float32), axis=-1)
        dists = jnp.where(task_done[..., None, :].astype(bool), 1e6, dists)
        min_dist = jnp.min(dists, axis=-1, keepdims=True) / GRID_SIZE
        i_in_per = jnp.concatenate(
            [robot_pos.astype(jnp.float32) / GRID_SIZE, min_dist], axis=-1
        )

        # --- Inject per-robot Gaussian noise ---
        noise_key_g = self.make_rng("noise")
        noise_key_s = self.make_rng("noise")
        noise_key_i = self.make_rng("noise")
        g_in_per = g_in_per + sigma_g_per[..., None] * jax.random.normal(noise_key_g, g_in_per.shape)
        s_in_per = s_in_per + sigma_s_per[..., None] * jax.random.normal(noise_key_s, s_in_per.shape)
        i_in_per = i_in_per + sigma_i_per[..., None] * jax.random.normal(noise_key_i, i_in_per.shape)

        # --- Encoders ---
        c_g = nn.tanh(nn.Dense(self.embed_dim, name="g_enc1")(g_in_per))
        c_g = nn.tanh(nn.Dense(self.embed_dim, name="g_enc2")(c_g))
        c_s = nn.tanh(nn.Dense(self.embed_dim, name="s_enc1")(s_in_per))
        c_s = nn.tanh(nn.Dense(self.embed_dim, name="s_enc2")(c_s))
        c_i = nn.tanh(nn.Dense(self.embed_dim, name="i_enc1")(i_in_per))
        c_i = nn.tanh(nn.Dense(self.embed_dim, name="i_enc2")(c_i))

        # ===========================================================
        # BYZANTINE SPOOFING ATTACK (test-time only)
        #
        # Each robot in BYZANTINE_IDS has its three encoded contexts
        # replaced by the L2-normalised mean of the HONEST robots'
        # contexts (i.e. excluding ALL Byzantine peers, not just self).
        # This is the natural multi-adversary extension of the
        # single-spoofer attack: each Byzantine independently
        # impersonates the honest cohort. Two consequences:
        #   (a) Byzantine robots end up with identical context vectors,
        #       which is intentional --- the worst-case single direction
        #       for each individually is also the worst-case joint
        #       direction up to ties.
        #   (b) Honest robots see |BYZANTINE_IDS| spoofed peers in their
        #       coordination groups, doubling the leverage of the
        #       adversary compared to the 1-of-5 case.
        # ===========================================================
        if self.byzantine_active:
            # honest_mask: 1 for honest robots, 0 for Byzantine robots
            byz_indicator = jnp.zeros(N_ROBOTS, dtype=jnp.float32)
            for byz_id in BYZANTINE_IDS:
                byz_indicator = byz_indicator.at[byz_id].set(1.0)
            honest_mask = 1.0 - byz_indicator                          # (N_ROBOTS,)
            n_honest = honest_mask.sum()                               # scalar

            def _spoof(c):
                # c shape: (..., N_ROBOTS, d)
                weighted = c * honest_mask[..., None]                  # (..., N_ROBOTS, d)
                mean_honest = weighted.sum(axis=-2, keepdims=True) / n_honest  # (..., 1, d)
                # L2-normalise
                mean_honest = mean_honest / (jnp.linalg.norm(mean_honest, axis=-1, keepdims=True) + 1e-8)
                # Replace each Byzantine robot's row with mean_honest
                replaced = c
                for byz_id in BYZANTINE_IDS:
                    replaced = replaced.at[..., byz_id, :].set(mean_honest.squeeze(-2))
                return replaced
            c_g = _spoof(c_g)
            c_s = _spoof(c_s)
            c_i = _spoof(c_i)

        # --- Alignment scores ---
        def cos_sim(a, b):
            an = a / (jnp.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
            bn = b / (jnp.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
            return jnp.einsum("...id,...jd->...ij", an, bn)

        sim_g = cos_sim(c_g, c_g)
        sim_s = cos_sim(c_s, c_s)
        sim_i = cos_sim(c_i, c_i)
        alpha = (
            lam_g_per[..., :, None] * sim_g
            + lam_s_per[..., :, None] * sim_s
            + lam_i_per[..., :, None] * sim_i
        )

        eye = jnp.eye(N_ROBOTS, dtype=jnp.float32)
        coord_mask = (alpha > self.tau).astype(jnp.float32) * (1.0 - eye)
        group_size = coord_mask.sum(axis=-1, keepdims=True)

        # ===========================================================
        # GROUP FEATURE AGGREGATION
        # Either plain mean or trim-mean (drop highest and lowest alpha
        # peer per row before averaging).
        # ===========================================================
        if self.defense_trim:
            # For each row i, drop the peer (j != i, j in G_i) with the
            # highest alpha_{ij} AND the peer with the lowest alpha_{ij}
            # AMONG members of G_i. Then mean over the remaining.
            # Implementation: mask alpha to only peers in G_i (set
            # non-peers to -inf for max, +inf for min). Build a mask
            # that excludes the argmax and argmin of those masked
            # alphas. Use this masked mask to average c_i over peers.
            in_group = coord_mask  # (..., N_ROBOTS, N_ROBOTS) float
            # alpha but with non-peers replaced
            alpha_for_max = jnp.where(in_group > 0, alpha, -jnp.inf)
            alpha_for_min = jnp.where(in_group > 0, alpha, jnp.inf)
            argmax_peer = jnp.argmax(alpha_for_max, axis=-1)        # (..., N_ROBOTS)
            argmin_peer = jnp.argmin(alpha_for_min, axis=-1)        # (..., N_ROBOTS)
            # Build keep_mask = in_group AND (j != argmax) AND (j != argmin)
            idx_grid = jnp.arange(N_ROBOTS)
            not_argmax = (idx_grid[None, :] != argmax_peer[..., None]).astype(jnp.float32)
            not_argmin = (idx_grid[None, :] != argmin_peer[..., None]).astype(jnp.float32)
            keep_mask = in_group * not_argmax * not_argmin
            kept_size = keep_mask.sum(axis=-1, keepdims=True)
            # If trimming leaves < 1 peer, fall back to plain mean over in_group
            fallback = (kept_size < 1).astype(jnp.float32)
            final_mask = fallback * in_group + (1.0 - fallback) * keep_mask
            final_size = final_mask.sum(axis=-1, keepdims=True)
            group_feat = jnp.einsum("...ij,...jd->...id", final_mask, c_i) / (final_size + 1e-8)
            has_group = (final_size > 0).astype(jnp.float32)
            group_feat = has_group * group_feat + (1.0 - has_group) * c_i
        else:
            group_feat = jnp.einsum("...ij,...jd->...id", coord_mask, c_i) / (group_size + 1e-8)
            has_group = (group_size > 0).astype(jnp.float32)
            group_feat = has_group * group_feat + (1.0 - has_group) * c_i

        per_robot = jnp.concatenate([c_g, c_s, c_i, group_feat], axis=-1)

        # --- Actor head ---
        a = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="actor_h1")(per_robot))
        a = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="actor_h2")(a))
        logits = nn.Dense(N_ACTIONS, kernel_init=orthogonal(0.01),
                          bias_init=constant(0.0), name="actor_out")(a)

        # --- Critic head ---
        flat = per_robot.reshape(*batch, -1)
        v = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="critic_h1")(flat))
        v = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="critic_h2")(v))
        value = nn.Dense(1, kernel_init=orthogonal(1.0),
                         bias_init=constant(0.0), name="critic_out")(v).squeeze(-1)

        return logits, value


# ============================================================================
# Training (mirrors Exp 3 verbatim; just uses ByzAdaptiveHCActorCritic with
# byzantine_active=False and defense_trim=False during training)
# ============================================================================
class Transition(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    log_prob: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray


def train_policy(rng, adapt_mode: str, total_steps: int = 2_000_000):
    """Train one policy at sigma=0.1. adapt_mode in {'fixed', 'adaptive'}."""
    NUM_ENVS = 32
    NUM_STEPS = 128
    NUM_MINIBATCHES = 4
    UPDATE_EPOCHS = 4
    CLIP_EPS = 0.2
    GAE_LAMBDA = 0.95
    GAMMA = 0.99
    ENT_COEF = 0.01
    VF_COEF = 0.5
    MAX_GRAD_NORM = 0.5
    LR = 2.5e-4

    num_updates = total_steps // (NUM_ENVS * NUM_STEPS)
    minibatch_size = (NUM_ENVS * NUM_STEPS) // NUM_MINIBATCHES

    network = ByzAdaptiveHCActorCritic(
        adapt_deadline=(adapt_mode == "adaptive"),
        adapt_density=(adapt_mode == "adaptive"),
        byzantine_active=False,
        defense_trim=False,
    )

    rng, init_key, noise_key = jax.random.split(rng, 3)
    dummy = jnp.zeros((1, OBS_DIM))
    params = network.init({"params": init_key, "noise": noise_key}, dummy)

    def linear_schedule(count):
        frac = 1.0 - count / float(num_updates * UPDATE_EPOCHS * NUM_MINIBATCHES)
        return LR * jnp.maximum(frac, 0.0)

    tx = optax.chain(
        optax.clip_by_global_norm(MAX_GRAD_NORM),
        optax.adam(learning_rate=linear_schedule, eps=1e-5),
    )
    train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

    rng, reset_key = jax.random.split(rng)
    reset_keys = jax.random.split(reset_key, NUM_ENVS)
    env_state, obsv = jax.vmap(env_reset)(reset_keys)

    def _update_step(runner_state, _):
        def _env_step(runner_state, _):
            train_state, env_state, last_obs, rng = runner_state
            rng, action_key, step_key, noise_key = jax.random.split(rng, 4)
            logits, value = network.apply(
                train_state.params, last_obs, rngs={"noise": noise_key}
            )
            # logits: (NUM_ENVS, N_ROBOTS, N_ACTIONS); pick robot policy per env
            pi = distrax.Categorical(logits=logits)
            action = pi.sample(seed=action_key)             # (NUM_ENVS, N_ROBOTS)
            log_prob = pi.log_prob(action)                  # (NUM_ENVS, N_ROBOTS)
            step_keys = jax.random.split(step_key, NUM_ENVS)
            env_state_n, obsv_n, reward, done, _ = jax.vmap(env_step)(
                step_keys, env_state, action
            )
            transition = Transition(
                obs=last_obs, action=action, log_prob=log_prob, value=value,
                reward=reward, done=done,
            )
            return (train_state, env_state_n, obsv_n, rng), transition

        runner_state, traj_batch = jax.lax.scan(
            _env_step, runner_state, None, NUM_STEPS
        )
        train_state, env_state, last_obs, rng = runner_state
        rng, last_noise_key = jax.random.split(rng)
        _, last_value = network.apply(
            train_state.params, last_obs, rngs={"noise": last_noise_key}
        )

        def _gae(traj_batch, last_val):
            def _step(carry, transition):
                gae_, next_value = carry
                done, value, reward = transition.done, transition.value, transition.reward
                delta = reward + GAMMA * next_value * (1 - done.astype(jnp.float32)) - value
                gae_ = delta + GAMMA * GAE_LAMBDA * (1 - done.astype(jnp.float32)) * gae_
                return (gae_, value), gae_
            _, advantages = jax.lax.scan(
                _step, (jnp.zeros_like(last_val), last_val), traj_batch, reverse=True
            )
            return advantages, advantages + traj_batch.value
        advantages, targets = _gae(traj_batch, last_value)

        def _update_epoch(update_state, _):
            def _update_minibatch(carry, batch):
                train_state, rng = carry
                traj_mb, adv_mb, tgt_mb = batch

                def _loss(params, traj_mb, gae, tgt, noise_key):
                    logits, value = network.apply(
                        params, traj_mb.obs, rngs={"noise": noise_key}
                    )
                    pi = distrax.Categorical(logits=logits)
                    new_log_prob = pi.log_prob(traj_mb.action)
                    ratio = jnp.exp(new_log_prob - traj_mb.log_prob)
                    # mean over per-robot dims
                    gae_brd = gae[..., None]
                    gae_n = (gae_brd - gae_brd.mean()) / (gae_brd.std() + 1e-8)
                    pg_loss_1 = ratio * gae_n
                    pg_loss_2 = jnp.clip(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * gae_n
                    pg_loss = -jnp.minimum(pg_loss_1, pg_loss_2).mean()
                    value_pred_clipped = traj_mb.value + (value - traj_mb.value).clip(
                        -CLIP_EPS, CLIP_EPS
                    )
                    value_losses = jnp.square(value - tgt)
                    value_losses_clipped = jnp.square(value_pred_clipped - tgt)
                    v_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                    entropy = pi.entropy().mean()
                    return pg_loss + VF_COEF * v_loss - ENT_COEF * entropy

                rng, noise_key = jax.random.split(rng)
                grads = jax.grad(_loss)(
                    train_state.params, traj_mb, adv_mb, tgt_mb, noise_key
                )
                train_state = train_state.apply_gradients(grads=grads)
                return (train_state, rng), None

            train_state, traj_batch, advantages, targets, rng = update_state
            rng, perm_key = jax.random.split(rng)
            batch = (traj_batch, advantages, targets)
            batch_flat = jax.tree_util.tree_map(
                lambda x: x.reshape((-1,) + x.shape[2:]), batch
            )
            perm = jax.random.permutation(perm_key, NUM_ENVS * NUM_STEPS)
            batch_perm = jax.tree_util.tree_map(lambda x: x[perm], batch_flat)
            mbs = jax.tree_util.tree_map(
                lambda x: x.reshape((NUM_MINIBATCHES, -1) + x.shape[1:]), batch_perm
            )
            (train_state, rng), _ = jax.lax.scan(
                _update_minibatch, (train_state, rng), mbs
            )
            update_state = (train_state, traj_batch, advantages, targets, rng)
            return update_state, None

        update_state = (train_state, traj_batch, advantages, targets, rng)
        update_state, _ = jax.lax.scan(_update_epoch, update_state, None, UPDATE_EPOCHS)
        train_state = update_state[0]
        rng = update_state[-1]
        runner_state = (train_state, env_state, last_obs, rng)
        return runner_state, None

    runner_state = (train_state, env_state, obsv, rng)
    runner_state, _ = jax.lax.scan(_update_step, runner_state, None, num_updates)
    return runner_state[0]


# ============================================================================
# Evaluation harness
#
# Runs N_EVAL_EPS episodes (each up to MAX_STEPS) with a specified
# (adapt_mode, byzantine_active, defense_trim) configuration. Returns
# mean all-tasks-done rate and mean task completion across episodes.
#
# Implementation: vmap over N_EVAL_EPS parallel environments. For each
# env, run rollout for MAX_STEPS steps with the eval network. Track
# whether each episode achieved all_done before terminating.
# ============================================================================
N_EVAL_EPS = 64


def evaluate(
    params, adapt_mode: str, byzantine_active: bool, defense_trim: bool,
    rng,
):
    """Run N_EVAL_EPS evaluation episodes and report metrics."""
    network = ByzAdaptiveHCActorCritic(
        adapt_deadline=(adapt_mode == "adaptive"),
        adapt_density=(adapt_mode == "adaptive"),
        byzantine_active=byzantine_active,
        defense_trim=defense_trim,
    )

    # Override actions of the Byzantine robot to random:
    # we do this OUTSIDE the network apply, by replacing action[byz]
    # post-sampling.
    rng, reset_key = jax.random.split(rng)
    reset_keys = jax.random.split(reset_key, N_EVAL_EPS)
    env_state, obsv = jax.vmap(env_reset)(reset_keys)

    # Each episode runs for at most MAX_STEPS steps. We track:
    #   ep_done:        bool (N_EVAL_EPS,) — episode has terminated
    #   ep_all_done:    bool (N_EVAL_EPS,) — episode ended in all_done
    #   ep_task_compl:  float (N_EVAL_EPS,) — final task_done mean
    ep_done = jnp.zeros(N_EVAL_EPS, dtype=jnp.bool_)
    ep_all_done = jnp.zeros(N_EVAL_EPS, dtype=jnp.bool_)
    ep_task_compl = jnp.zeros(N_EVAL_EPS, dtype=jnp.float32)
    ep_steps = jnp.zeros(N_EVAL_EPS, dtype=jnp.int32)

    @jax.jit
    def _step(carry, _):
        env_state, obsv, ep_done, ep_all_done, ep_task_compl, ep_steps, rng = carry
        rng, noise_key, action_key, step_key, byz_key = jax.random.split(rng, 5)
        logits, _ = network.apply(params, obsv, rngs={"noise": noise_key})
        pi = distrax.Categorical(logits=logits)
        action = pi.sample(seed=action_key)
        # Replace each Byzantine robot's action with uniform random (if active).
        # Each Byzantine robot gets an independent random action per env per step.
        if byzantine_active:
            byz_keys = jax.random.split(byz_key, len(BYZANTINE_IDS))
            for k_idx, byz_id in enumerate(BYZANTINE_IDS):
                random_byz = jax.random.randint(byz_keys[k_idx], (N_EVAL_EPS,), 0, N_ACTIONS)
                action = action.at[:, byz_id].set(random_byz)
        step_keys = jax.random.split(step_key, N_EVAL_EPS)
        env_state_n, obsv_n, _, done, info = jax.vmap(env_step)(
            step_keys, env_state, action
        )
        # Record terminations on this step (only the FIRST termination per env)
        new_termination = done & (~ep_done)
        ep_all_done = ep_all_done | (new_termination & info["all_done"])
        ep_task_compl = jnp.where(new_termination, info["task_completion"], ep_task_compl)
        ep_steps = jnp.where(new_termination, ep_steps + 1, ep_steps)
        ep_done = ep_done | done
        return (env_state_n, obsv_n, ep_done, ep_all_done, ep_task_compl,
                ep_steps, rng), None

    carry = (env_state, obsv, ep_done, ep_all_done, ep_task_compl, ep_steps, rng)
    carry, _ = jax.lax.scan(_step, carry, None, MAX_STEPS * 2)  # generous horizon

    _, _, ep_done_f, ep_all_done_f, ep_task_compl_f, _, _ = carry

    # For envs that never terminated (unlikely), treat all_done as False
    # and task_completion as the final state of their last obs (we don't
    # track this; report as 0). For our env, deadline always terminates
    # by step 100 + first-task latency, so this should fire on 0 envs.
    return {
        "all_tasks_done_rate": float(ep_all_done_f.astype(jnp.float32).mean()),
        "task_completion": float(ep_task_compl_f.mean()),
        "n_terminated": int(ep_done_f.sum()),
    }


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./results/exp6_byz")
    parser.add_argument("--total_steps", type=int, default=2_000_000)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = jax.random.PRNGKey(args.seed)
    rng, train_key_fixed, train_key_adapt, eval_key = jax.random.split(rng, 4)

    print("=" * 72)
    print(f"Experiment 6: Test-time Byzantine adversary  |  seed = {args.seed}")
    print(f"sigma = {SIGMA}  |  tau = {TAU}")
    print(f"Byzantine robots = {list(BYZANTINE_IDS)}  "
          f"({len(BYZANTINE_IDS)} of {N_ROBOTS}, "
          f"{100 * len(BYZANTINE_IDS) / N_ROBOTS:.0f}% compromise rate)")
    print(f"Eval episodes per condition = {N_EVAL_EPS}")
    print("=" * 72)

    # --- Train Fixed-DP policy ---
    t0 = time.time()
    print("\n[1/2] Training Fixed-DP policy at sigma=0.1 ...")
    fixed_state = train_policy(train_key_fixed, "fixed", args.total_steps)
    print(f"      done in {time.time() - t0:.1f}s")

    # --- Train Adaptive-DP policy ---
    t1 = time.time()
    print("\n[2/2] Training Adaptive-DP policy at sigma_base=0.1 ...")
    adaptive_state = train_policy(train_key_adapt, "adaptive", args.total_steps)
    print(f"      done in {time.time() - t1:.1f}s")

    # --- Evaluate six conditions ---
    print("\nEvaluating 6 conditions...")
    conditions = [
        ("Fixed-DP",    "fixed",    False, False, fixed_state),
        ("Fixed-DP",    "fixed",    True,  False, fixed_state),
        ("Fixed-DP",    "fixed",    True,  True,  fixed_state),
        ("Adaptive-DP", "adaptive", False, False, adaptive_state),
        ("Adaptive-DP", "adaptive", True,  False, adaptive_state),
        ("Adaptive-DP", "adaptive", True,  True,  adaptive_state),
    ]

    results = []
    print(f"{'method':<14}{'attack':<14}{'defense':<14}{'all_done':>10}{'task_compl':>12}")
    print("-" * 72)
    for label, mode, byz, defense, ts in conditions:
        rng, sub = jax.random.split(rng)
        out = evaluate(ts.params, mode, byz, defense, sub)
        attack_str = "Byzantine" if byz else "clean"
        defense_str = "trim-mean" if defense else "—"
        print(f"{label:<14}{attack_str:<14}{defense_str:<14}"
              f"{out['all_tasks_done_rate']:>10.4f}{out['task_completion']:>12.4f}")
        results.append({
            "method": label, "adapt_mode": mode, "byzantine": byz,
            "defense_trim": defense, **out,
        })

    # --- Save ---
    np.savez(
        os.path.join(args.output_dir, "metrics.npz"),
        seed=args.seed,
        results=np.array(results, dtype=object),
        sigma=SIGMA, tau=TAU, byzantine_ids=np.array(BYZANTINE_IDS),
        n_eval_eps=N_EVAL_EPS,
    )
    with open(os.path.join(args.output_dir, "summary.csv"), "w") as f:
        f.write("method,adapt_mode,byzantine,defense_trim,all_tasks_done_rate,task_completion\n")
        for r in results:
            f.write(f"{r['method']},{r['adapt_mode']},{r['byzantine']},"
                    f"{r['defense_trim']},{r['all_tasks_done_rate']:.6f},"
                    f"{r['task_completion']:.6f}\n")

    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()
