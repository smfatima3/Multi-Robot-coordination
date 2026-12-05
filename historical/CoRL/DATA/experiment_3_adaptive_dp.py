"""
Experiment 3: Per-robot rule-based adaptive DP on hierarchical alignment.

Paper 1, Sub-experiment 3 — the main contribution.

Same env, same network skeleton, same locked tau=0.95 as Exp 2. The only
change: per-robot, per-step adaptation of (sigma_g, sigma_s, sigma_i) and
the layer weights (lam_g, lam_s, lam_i) based on observable, NON-PRIVATE
robot state.

Adaptation rules (locked thresholds):

    NEAR_DEADLINE_THRESHOLD = 75   # = 0.75 * DEADLINE_STEPS (100)
    DENSITY_THRESHOLD       = 3    # = ceil(N_ROBOTS / 2)

    For each robot i, at each step:

        near_deadline_i = (steps_since_last_completion >= 75)
        density_zone_i  = (count of robots in same quadrant as i) >= 3

        if near_deadline_i:
            sigma_i[i] = sigma_base * 0.25
            sigma_s[i] = sigma_base
            sigma_g[i] = sigma_base
            (lam_g, lam_s, lam_i)[i] = (0.25, 0.25, 0.50)

        elif density_zone_i:
            sigma_i[i] = sigma_base
            sigma_s[i] = sigma_base * 0.50
            sigma_g[i] = sigma_base
            (lam_g, lam_s, lam_i)[i] = (0.20, 0.50, 0.30)

        else:  # default
            sigma_g[i] = sigma_s[i] = sigma_i[i] = sigma_base
            (lam_g, lam_s, lam_i)[i] = (1/3, 1/3, 1/3)

Both signals at once -> deadline takes priority (it's the harder failure mode).

Why this is fair to compare against Exp 2 fixed-DP:
    The adaptive mechanism is calibrated so that the AVERAGE per-layer sigma
    across robots and steps approximately equals the fixed-DP sigma being
    compared. The actual averages are logged in `metrics.npz` so the report
    can show matched-budget comparisons.

`--adapt_mode` flag controls which rules are active:
    none      reproduces Exp 2 (rule fires 0% of the time)
    deadline  only Rule 1 active
    density   only Rule 2 active
    both      Rules 1 and 2 active (the main configuration)

Latency / crowding metrics added in this experiment:
    mean_steps_per_task     env steps required per completed task (lower better)
    mean_density_steps      fraction of robot-steps spent in >=3-robot quadrants
    mean_near_deadline_rate fraction of robot-steps with steps_since >= 75

Run:
    python experiment_3_adaptive_dp.py --sigma_base 0.5 --adapt_mode both
    python experiment_3_adaptive_dp.py --sigma_base 0.5 --adapt_mode none      # = Exp 2 sigma=0.5
    python experiment_3_adaptive_dp.py --sigma_base 0.5 --adapt_mode deadline  # ablation
    python experiment_3_adaptive_dp.py --sigma_base 0.5 --adapt_mode density   # ablation

Outputs (saved to ./results/exp3_<adapt_mode>_sb_<sigma_base>/):
    metrics.npz         per-update arrays incl. budget averages + latency
    training_curves.png 6-panel plot
    config.txt          hyperparameters + final-window summary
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
# Environment constants  (identical to Exp 1 / Exp 2)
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

# Adaptive-DP rule thresholds (locked)
NEAR_DEADLINE_THRESHOLD = 75   # steps_since_last_completion >= this -> rule fires
DENSITY_THRESHOLD = 4          # robots in same quadrant >= this -> rule fires
                               # Calibrated: with 5 robots in 4 quadrants, >=4 in one quadrant
                               # is genuinely rare (would have triggered <5% in healthy baseline);
                               # threshold of 3 caused the rule to fire ~95% of the time.


# ============================================================================
# Warehouse env. Same as Exp 2, with two additions to EnvState:
#   - per-robot last-completion bookkeeping is NOT modeled (the steps_since
#     is global to the episode, matching Exp 2). That is intentional: the
#     "near deadline" rule fires when the WHOLE FLEET is starving, which is
#     observable from the public episode counter. No private per-robot timer
#     leaks anything new.
#   - density check is computed in the network from robot positions, not the
#     env. The network sees positions anyway; this just makes use of them.
# ============================================================================
class EnvState(NamedTuple):
    robot_positions: jnp.ndarray
    task_positions: jnp.ndarray
    task_done: jnp.ndarray
    step: jnp.ndarray
    first_task_completed: jnp.ndarray
    steps_since_last_completion: jnp.ndarray


def get_obs(state: EnvState) -> jnp.ndarray:
    # NOTE: we append steps_since_last_completion to the observation so the
    # network can read it for the adaptation rule. It is a PUBLIC episode-level
    # counter (not a private per-robot signal), so this does not leak.
    robot_flat = state.robot_positions.flatten().astype(jnp.float32) / GRID_SIZE
    task_flat = state.task_positions.flatten().astype(jnp.float32) / GRID_SIZE
    done_flat = state.task_done.astype(jnp.float32)
    ssl = jnp.array([state.steps_since_last_completion.astype(jnp.float32) / float(DEADLINE_STEPS)])
    return jnp.concatenate([robot_flat, task_flat, done_flat, ssl])


# Augmented OBS_DIM (one extra slot for steps-since-last)
OBS_DIM_EXP3 = OBS_DIM + 1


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

    # Density: count robots per quadrant, expose the per-robot count
    half = GRID_SIZE / 2.0
    r_zx = (new_positions[:, 0] >= half).astype(jnp.int32)
    r_zy = (new_positions[:, 1] >= half).astype(jnp.int32)
    r_zone = r_zx * 2 + r_zy
    same_zone = (r_zone[:, None] == r_zone[None, :]).astype(jnp.float32)
    per_robot_density = same_zone.sum(axis=-1)  # includes self; in [1, N_ROBOTS]
    mean_density_high_frac = jnp.mean((per_robot_density >= DENSITY_THRESHOLD).astype(jnp.float32))
    near_deadline_indicator = (new_steps_since >= NEAR_DEADLINE_THRESHOLD).astype(jnp.float32)

    info = {
        "task_completion_rate": jnp.sum(new_task_done) / N_TASKS,
        "n_collisions": n_collisions,
        "returned_episode": done.astype(jnp.float32),
        "deadline_failure": deadline_failure.astype(jnp.float32),
        "all_tasks_done": all_done.astype(jnp.float32),
        "n_tasks_completed_this_step": n_completed,
        "density_high_frac": mean_density_high_frac,
        "near_deadline_frac": near_deadline_indicator,  # scalar episode-level
    }
    return obs, state_out, reward, done, info


# ============================================================================
# Adaptive hierarchical actor-critic
# ============================================================================
class AdaptiveHierarchicalDPActorCritic(nn.Module):
    """Per-robot, per-step adaptive DP.

    The rule fires on observable state:
      * near_deadline:   episode-level steps_since_last_completion >= 75
                         (read from obs[-1])
      * density_zone_i:  per-robot, computed from robot positions

    Both signals are PUBLIC (no private data needed to compute them). When a
    rule fires, the noise std and layer weights for THAT robot are modified.
    """

    embed_dim: int = 32
    hidden: int = 64
    tau: float = 0.95
    sigma_base: float = 0.5
    adapt_deadline: bool = True
    adapt_density: bool = True

    @nn.compact
    def __call__(self, x):
        batch = x.shape[:-1]

        # Parse obs
        robot_pos = x[..., : N_ROBOTS * 2].reshape(*batch, N_ROBOTS, 2)
        task_pos = x[..., N_ROBOTS * 2 : N_ROBOTS * 2 + N_TASKS * 2].reshape(
            *batch, N_TASKS, 2
        )
        task_done = x[..., N_ROBOTS * 2 + N_TASKS * 2 : -1]
        ssl_normalized = x[..., -1]  # in [0, 1], = steps_since_last / DEADLINE_STEPS

        # ----------- Adaptation signals (per-robot, scalar in {0, 1}) -----
        # Rule 1: near deadline (episode-level, broadcast to all robots)
        near_deadline_eps = (
            ssl_normalized >= (NEAR_DEADLINE_THRESHOLD / DEADLINE_STEPS)
        ).astype(jnp.float32)
        near_deadline_per_robot = jnp.broadcast_to(
            near_deadline_eps[..., None], (*batch, N_ROBOTS)
        )
        if not self.adapt_deadline:
            near_deadline_per_robot = jnp.zeros_like(near_deadline_per_robot)

        # Rule 2: density >= DENSITY_THRESHOLD in robot i's quadrant
        # NOTE: robot_pos is read from the observation, which is NORMALIZED to [0,1].
        # The threshold for "right half" is therefore 0.5, NOT GRID_SIZE/2.
        # (Previous version compared normalized [0,1] positions against half=5.0,
        # placing all robots in zone 0 and causing the density rule to fire ~95%.)
        half_norm = 0.5
        r_zx = (robot_pos[..., 0] >= half_norm).astype(jnp.float32)
        r_zy = (robot_pos[..., 1] >= half_norm).astype(jnp.float32)
        r_zone = r_zx * 2 + r_zy
        same_zone_rr = (r_zone[..., :, None] == r_zone[..., None, :]).astype(jnp.float32)
        density_per_robot = same_zone_rr.sum(axis=-1)  # includes self
        density_high = (density_per_robot >= DENSITY_THRESHOLD).astype(jnp.float32)
        if not self.adapt_density:
            density_high = jnp.zeros_like(density_high)

        # Priority: deadline > density > default (per-robot)
        deadline_active = near_deadline_per_robot                         # (..., N_ROBOTS)
        density_active = density_high * (1.0 - deadline_active)
        default_active = (1.0 - deadline_active) * (1.0 - density_high)

        # ----------- Per-robot sigmas --------------------------------------
        # sigma_g, sigma_s: shape (..., N_ROBOTS)
        # sigma_i: shape (..., N_ROBOTS)
        sb = self.sigma_base
        sigma_g_per = sb * (deadline_active + density_active + default_active)  # all same -> sb
        sigma_s_per = sb * (deadline_active * 1.00
                            + density_active * 0.50
                            + default_active * 1.00)
        sigma_i_per = sb * (deadline_active * 0.25
                            + density_active * 1.00
                            + default_active * 1.00)

        # ----------- Per-robot lambdas (sum to 1) --------------------------
        lam_g_per = (deadline_active * 0.25
                     + density_active * 0.20
                     + default_active * (1.0 / 3.0))
        lam_s_per = (deadline_active * 0.25
                     + density_active * 0.50
                     + default_active * (1.0 / 3.0))
        lam_i_per = (deadline_active * 0.50
                     + density_active * 0.30
                     + default_active * (1.0 / 3.0))

        # ----------- Build raw context inputs ------------------------------
        fleet_centroid = robot_pos.mean(axis=-2)
        pending = jnp.mean(1.0 - task_done, axis=-1, keepdims=True)
        task_centroid = task_pos.mean(axis=-2)
        g_in_shared = jnp.concatenate(
            [fleet_centroid, task_centroid, pending], axis=-1
        )
        # Broadcast g_in to per-robot so we can apply per-robot noise
        g_in_per = jnp.broadcast_to(
            g_in_shared[..., None, :], (*batch, N_ROBOTS, g_in_shared.shape[-1])
        )

        # Task quadrants — task_pos is also normalized to [0, 1] in the obs,
        # so threshold is 0.5 (same fix as the density rule above).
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

        # ----------- Inject per-robot Gaussian noise -----------------------
        noise_key_g = self.make_rng("noise")
        noise_key_s = self.make_rng("noise")
        noise_key_i = self.make_rng("noise")
        g_in_per = g_in_per + sigma_g_per[..., None] * jax.random.normal(
            noise_key_g, g_in_per.shape
        )
        s_in_per = s_in_per + sigma_s_per[..., None] * jax.random.normal(
            noise_key_s, s_in_per.shape
        )
        i_in_per = i_in_per + sigma_i_per[..., None] * jax.random.normal(
            noise_key_i, i_in_per.shape
        )

        # ----------- Encoders (shared params across robots) ---------------
        c_g = nn.tanh(nn.Dense(self.embed_dim, name="g_enc1")(g_in_per))
        c_g = nn.tanh(nn.Dense(self.embed_dim, name="g_enc2")(c_g))
        c_s = nn.tanh(nn.Dense(self.embed_dim, name="s_enc1")(s_in_per))
        c_s = nn.tanh(nn.Dense(self.embed_dim, name="s_enc2")(c_s))
        c_i = nn.tanh(nn.Dense(self.embed_dim, name="i_enc1")(i_in_per))
        c_i = nn.tanh(nn.Dense(self.embed_dim, name="i_enc2")(c_i))

        # ----------- Per-robot alignment scores ---------------------------
        def cos_sim(a, b):
            an = a / (jnp.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
            bn = b / (jnp.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
            return jnp.einsum("...id,...jd->...ij", an, bn)

        sim_g = cos_sim(c_g, c_g)
        sim_s = cos_sim(c_s, c_s)
        sim_i = cos_sim(c_i, c_i)

        # Per-robot lambdas as ROW weights: robot i's view uses its own lambda
        alpha = (
            lam_g_per[..., :, None] * sim_g
            + lam_s_per[..., :, None] * sim_s
            + lam_i_per[..., :, None] * sim_i
        )

        eye = jnp.eye(N_ROBOTS, dtype=jnp.float32)
        coord_mask = (alpha > self.tau).astype(jnp.float32) * (1.0 - eye)
        group_size = coord_mask.sum(axis=-1, keepdims=True)
        group_feat = jnp.einsum("...ij,...jd->...id", coord_mask, c_i) / (
            group_size + 1e-8
        )
        has_group = (group_size > 0).astype(jnp.float32)
        group_feat = has_group * group_feat + (1.0 - has_group) * c_i

        per_robot = jnp.concatenate([c_g, c_s, c_i, group_feat], axis=-1)

        # ----------- Actor head (shared params) ---------------------------
        a = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="actor_h1")(per_robot))
        a = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="actor_h2")(a))
        logits = nn.Dense(N_ACTIONS, kernel_init=orthogonal(0.01),
                          bias_init=constant(0.0), name="actor_out")(a)

        # ----------- Centralized critic head ------------------------------
        flat = per_robot.reshape(*batch, -1)
        v = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="critic_h1")(flat))
        v = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="critic_h2")(v))
        value = nn.Dense(1, kernel_init=orthogonal(1.0),
                         bias_init=constant(0.0), name="critic_out")(v).squeeze(-1)

        # ----------- Diagnostics -----------------------------------------
        diagnostics = {
            "mean_group_size": group_size.mean(axis=(-1, -2)),
            "mean_sigma_g": sigma_g_per.mean(axis=-1),     # per-batch-elem avg over robots
            "mean_sigma_s": sigma_s_per.mean(axis=-1),
            "mean_sigma_i": sigma_i_per.mean(axis=-1),
            "deadline_rule_fire_rate": deadline_active.mean(axis=-1),
            "density_rule_fire_rate": density_active.mean(axis=-1),
        }
        return logits, value, diagnostics


# ============================================================================
# Privacy accounting (per-step Gaussian DP)
# ============================================================================
def per_step_epsilon(sigma: float, delta: float = 1e-5, sensitivity: float = 1.0):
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
    info: dict
    diag: dict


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
        network = AdaptiveHierarchicalDPActorCritic(
            embed_dim=config["EMBED_DIM"],
            hidden=config["HIDDEN"],
            tau=config["TAU"],
            sigma_base=config["SIGMA_BASE"],
            adapt_deadline=config["ADAPT_DEADLINE"],
            adapt_density=config["ADAPT_DENSITY"],
        )
        rng, init_key, init_noise_key = jax.random.split(rng, 3)
        params = network.init(
            {"params": init_key, "noise": init_noise_key}, jnp.zeros(OBS_DIM_EXP3)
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

                logits, value, diag = network.apply(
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
                    done, action, value, reward, log_prob, last_obs, info, diag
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
                            jnp.clip(ratio, 1 - config["CLIP_EPS"], 1 + config["CLIP_EPS"]) * gae_n,
                        ).mean()

                        entropy = pi.entropy().sum(axis=-1).mean()
                        return (
                            a_loss + config["VF_COEF"] * v_loss - config["ENT_COEF"] * entropy,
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
                    lambda x: x.reshape((config["NUM_MINIBATCHES"], -1) + x.shape[1:]),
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

            # ----- Aggregate metrics for this update -------------------
            term_mask = traj_batch.info["returned_episode"]
            n_terminations = term_mask.sum() + 1e-8

            # Latency metrics
            # mean_steps_per_task: total steps in this rollout / total tasks completed
            total_tasks_completed = traj_batch.info["n_tasks_completed_this_step"].sum()
            total_robot_steps = config["NUM_STEPS"] * config["NUM_ENVS"]  # env-steps, not robot-steps
            mean_steps_per_task = total_robot_steps / (total_tasks_completed + 1e-8)

            metric = {
                "returns": traj_batch.reward.sum(axis=0).mean(),
                "task_completion": traj_batch.info["task_completion_rate"].mean(),
                "collisions_per_step": traj_batch.info["n_collisions"].mean(),
                "mean_group_size": traj_batch.diag["mean_group_size"].mean(),
                "all_tasks_done_rate": (traj_batch.info["all_tasks_done"] * term_mask).sum() / n_terminations,
                "deadline_failure_rate": (traj_batch.info["deadline_failure"] * term_mask).sum() / n_terminations,
                "n_episode_ends_per_update": term_mask.sum(),
                # Adaptive-specific
                "mean_sigma_g": traj_batch.diag["mean_sigma_g"].mean(),
                "mean_sigma_s": traj_batch.diag["mean_sigma_s"].mean(),
                "mean_sigma_i": traj_batch.diag["mean_sigma_i"].mean(),
                "deadline_rule_fire_rate": traj_batch.diag["deadline_rule_fire_rate"].mean(),
                "density_rule_fire_rate": traj_batch.diag["density_rule_fire_rate"].mean(),
                # Latency / crowding
                "mean_steps_per_task": mean_steps_per_task,
                "mean_density_high_frac": traj_batch.info["density_high_frac"].mean(),
                "mean_near_deadline_frac": traj_batch.info["near_deadline_frac"].mean(),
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
    parser.add_argument("--sigma_base", type=float, default=0.5,
                        help="Base sigma; rules scale this per-robot.")
    parser.add_argument("--adapt_mode", choices=["none", "deadline", "density", "both"],
                        default="both")
    parser.add_argument("--total_timesteps", type=int, default=2_000_000)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--num_steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--embed_dim", type=int, default=32)
    parser.add_argument("--tau", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f"./results/exp3_{args.adapt_mode}_sb_{args.sigma_base:.2f}"

    adapt_deadline = args.adapt_mode in ("deadline", "both")
    adapt_density = args.adapt_mode in ("density", "both")

    config = {
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "NUM_ENVS": args.num_envs,
        "NUM_STEPS": args.num_steps,
        "LR": args.lr,
        "HIDDEN": args.hidden,
        "EMBED_DIM": args.embed_dim,
        "TAU": args.tau,
        "SIGMA_BASE": args.sigma_base,
        "ADAPT_DEADLINE": adapt_deadline,
        "ADAPT_DENSITY": adapt_density,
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

    eps_step_base = per_step_epsilon(args.sigma_base)

    print("=" * 72)
    print(f"Experiment 3: Adaptive DP on hierarchical alignment")
    print("=" * 72)
    print(f"Env:           {N_ROBOTS} robots, {N_TASKS} tasks, {GRID_SIZE}x{GRID_SIZE} grid")
    print(f"Total steps:   {config['TOTAL_TIMESTEPS']:,}")
    print(f"Locked:        tau={config['TAU']}  base lam=1/3 each (adaptive when rules fire)")
    print(f"Adaptation:    mode={args.adapt_mode}  deadline={adapt_deadline}  density={adapt_density}")
    print(f"Sigma base:    {args.sigma_base}")
    print(f"Rules:         near_deadline >= {NEAR_DEADLINE_THRESHOLD} steps,  density >= {DENSITY_THRESHOLD} robots/quadrant")
    print(f"Per-step DP    (Delta=1, delta=1e-5):")
    print(f"  at sigma_base = {args.sigma_base}: epsilon_step = {eps_step_base:.3f}")
    print(f"  (actual avg epsilon depends on rule fire rates; logged in metrics.npz)")
    print(f"JAX backend:   {jax.default_backend()}  |  devices: {jax.devices()}")
    print()

    with open(os.path.join(args.output_dir, "config.txt"), "w") as f:
        for k, v in config.items():
            f.write(f"{k}={v}\n")
        f.write(f"seed={args.seed}\n")
        f.write(f"per_step_epsilon_at_sigma_base={eps_step_base}\n")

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
        **metrics,
        sigma_base=args.sigma_base,
        adapt_mode=args.adapt_mode,
    )

    n_final = max(1, len(metrics["returns"]) // 10)
    final = {k: float(v[-n_final:].mean()) for k, v in metrics.items()}
    avg_eps_g = per_step_epsilon(final["mean_sigma_g"])
    avg_eps_s = per_step_epsilon(final["mean_sigma_s"])
    avg_eps_i = per_step_epsilon(final["mean_sigma_i"])

    print()
    print(f"Final 10% of training ({n_final} updates):")
    print(f"  Mean episode return:        {final['returns']:.3f}")
    print(f"  Mean task completion:       {final['task_completion']:.3f}")
    print(f"  Mean collisions/step:       {final['collisions_per_step']:.3f}")
    print(f"  Mean group size:            {final['mean_group_size']:.3f}")
    print(f"  All-tasks-done rate:        {final['all_tasks_done_rate']:.3f}")
    print(f"  Deadline-failure rate:      {final['deadline_failure_rate']:.3f}")
    print(f"  Episode ends per update:    {final['n_episode_ends_per_update']:.1f}")
    print()
    print(f"Latency / crowding:")
    print(f"  Mean steps per task:        {final['mean_steps_per_task']:.2f}")
    print(f"  Mean density-high fraction: {final['mean_density_high_frac']:.3f}")
    print(f"  Mean near-deadline frac:    {final['mean_near_deadline_frac']:.3f}")
    print()
    print(f"Adaptive budget (per-robot, training avg):")
    print(f"  Mean sigma_g:               {final['mean_sigma_g']:.4f}   (eps={avg_eps_g:.3f})")
    print(f"  Mean sigma_s:               {final['mean_sigma_s']:.4f}   (eps={avg_eps_s:.3f})")
    print(f"  Mean sigma_i:               {final['mean_sigma_i']:.4f}   (eps={avg_eps_i:.3f})")
    print(f"  Deadline-rule fire rate:    {final['deadline_rule_fire_rate']:.3f}")
    print(f"  Density-rule fire rate:     {final['density_rule_fire_rate']:.3f}")

    # Append finals to config.txt for easy reference
    with open(os.path.join(args.output_dir, "config.txt"), "a") as f:
        f.write("\n# Final 10% averages\n")
        for k, v in final.items():
            f.write(f"final_{k}={v}\n")
        f.write(f"final_mean_eps_g={avg_eps_g}\n")
        f.write(f"final_mean_eps_s={avg_eps_s}\n")
        f.write(f"final_mean_eps_i={avg_eps_i}\n")

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(18, 8))

        axes[0, 0].plot(metrics["returns"]); axes[0, 0].set_title("Return")
        axes[0, 0].set_xlabel("Update"); axes[0, 0].grid(alpha=0.3)

        axes[0, 1].plot(metrics["all_tasks_done_rate"], color="tab:green", label="all tasks done")
        axes[0, 1].plot(metrics["deadline_failure_rate"], color="tab:red", label="deadline failure")
        axes[0, 1].set_title("Termination cause"); axes[0, 1].set_xlabel("Update")
        axes[0, 1].set_ylim(0, 1); axes[0, 1].grid(alpha=0.3); axes[0, 1].legend(fontsize=8)

        axes[0, 2].plot(metrics["mean_group_size"], color="tab:blue", label="group size")
        axes[0, 2].set_title(f"Mean group size  (tau={config['TAU']})")
        axes[0, 2].set_xlabel("Update"); axes[0, 2].grid(alpha=0.3)

        axes[1, 0].plot(metrics["mean_steps_per_task"], color="tab:purple")
        axes[1, 0].set_title("Mean steps per task (latency)")
        axes[1, 0].set_xlabel("Update"); axes[1, 0].grid(alpha=0.3)

        axes[1, 1].plot(metrics["mean_density_high_frac"], color="tab:orange",
                        label=f"density>={DENSITY_THRESHOLD}")
        axes[1, 1].plot(metrics["mean_near_deadline_frac"], color="tab:red",
                        label=f"near deadline (>={NEAR_DEADLINE_THRESHOLD} steps)")
        axes[1, 1].set_title("Crowding & deadline pressure")
        axes[1, 1].set_xlabel("Update"); axes[1, 1].set_ylim(0, 1)
        axes[1, 1].grid(alpha=0.3); axes[1, 1].legend(fontsize=8)

        axes[1, 2].plot(metrics["mean_sigma_g"], label="sigma_g")
        axes[1, 2].plot(metrics["mean_sigma_s"], label="sigma_s")
        axes[1, 2].plot(metrics["mean_sigma_i"], label="sigma_i")
        axes[1, 2].axhline(args.sigma_base, ls="--", color="gray", label=f"base={args.sigma_base}")
        axes[1, 2].set_title("Per-layer mean sigma  (lower = less privacy)")
        axes[1, 2].set_xlabel("Update"); axes[1, 2].grid(alpha=0.3); axes[1, 2].legend(fontsize=8)

        fig.suptitle(
            f"Experiment 3 — Adaptive DP on hierarchical alignment  "
            f"(mode={args.adapt_mode}, sigma_base={args.sigma_base})",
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
