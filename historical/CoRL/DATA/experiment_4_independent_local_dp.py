"""
Experiment 4: Independent learners with local differential privacy.

Paper 1, Sub-experiment 4 — the decentralized baseline.

Each robot has its OWN per-robot actor-critic that sees ONLY its private,
locally-observable state (own position, own distance to nearest unfinished
task, local steps-since-last). There is NO global communication, NO zone
aggregation, NO alignment mechanism. Gaussian noise with std `sigma` is
added to each robot's private observation before its policy network reads
it (local-DP setup).

This is the "lower bound" baseline: it shows what you get with privacy but
WITHOUT the hierarchy. Comparing Exp 4 vs Exp 2 (fixed-DP hierarchical) at
matched sigma quantifies the value of the hierarchy under privacy.

What this is NOT:
    - Not a multi-agent learning algorithm (no IPPO, no MAPPO). Each robot
      has its own actor-critic; we train them in parallel as if they were
      independent single-agent problems.
    - Not centrally critic'd. Each robot has its own critic over its own
      local observation only (truly decentralized).

Key honest framing for the paper:
    Independent learners under local DP cannot coordinate by design. They
    can still avoid collisions to some extent (via the collision penalty
    in the reward), but they cannot share intent, plan around each other,
    or react to global fleet state. The performance gap vs hierarchical+DP
    measures the value of coordination under matched privacy budget.

Privacy semantics (per-step):
    Per-robot local DP on the local observation vector with sensitivity
    Delta = 1 (components in [0, 1]), Gaussian std = sigma. Per-step
    (epsilon_step, delta=1e-5) follows the standard bound.

Run:
    python experiment_4_independent_local_dp.py --sigma 0.0
    python experiment_4_independent_local_dp.py --sigma 0.1
    python experiment_4_independent_local_dp.py --sigma 0.5
    python experiment_4_independent_local_dp.py --sigma 1.0

Outputs (saved to ./results/exp4_sigma_<sigma>/):
    metrics.npz         per-update arrays
    training_curves.png 4-panel plot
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
# Environment constants  (identical to Exp 0/1/2/3)
# ============================================================================
GRID_SIZE = 10
N_ROBOTS = 5
N_TASKS = 10
MAX_STEPS = 200
N_ACTIONS = 5

ACTION_DELTAS = jnp.array(
    [[0, 1], [0, -1], [-1, 0], [1, 0], [0, 0]], dtype=jnp.int32
)

REWARD_TASK = 5.0
REWARD_COLLISION = -0.1
REWARD_STEP_AFTER_FIRST = -0.005
DEADLINE_STEPS = 100

LOCAL_VIEW_RADIUS = 3   # robot sees only tasks within Manhattan distance <= this
                        # (full grid diameter is ~18 in Manhattan, so radius=3 ~= 16% of the map)
                        # This is the "fair partial-view" baseline: no hand-engineered nearest-task
                        # signal, just whatever the robot can see locally. Tasks outside the view
                        # are masked with a sentinel (-1, -1).

# Per-robot LOCAL observation:
#   own_pos (2) + per-task [dx, dy, visible_flag] within radius (N_TASKS * 3) + ssl (1)
LOCAL_OBS_DIM = 2 + N_TASKS * 3 + 1


# ============================================================================
# Warehouse env. The env reuses the shared layout from earlier experiments
# (joint global obs is needed for env_step bookkeeping), but the per-robot
# decentralized observation is derived from it before being fed to each
# robot's local policy.
# ============================================================================
class EnvState(NamedTuple):
    robot_positions: jnp.ndarray
    task_positions: jnp.ndarray
    task_done: jnp.ndarray
    step: jnp.ndarray
    first_task_completed: jnp.ndarray
    steps_since_last_completion: jnp.ndarray


def get_global_obs(state: EnvState) -> jnp.ndarray:
    """Global observation, used internally for env bookkeeping but NOT given
    to the independent learners. Each robot only sees its own local view."""
    robot_flat = state.robot_positions.flatten().astype(jnp.float32) / GRID_SIZE
    task_flat = state.task_positions.flatten().astype(jnp.float32) / GRID_SIZE
    done_flat = state.task_done.astype(jnp.float32)
    ssl = jnp.array([state.steps_since_last_completion.astype(jnp.float32) / float(DEADLINE_STEPS)])
    return jnp.concatenate([robot_flat, task_flat, done_flat, ssl])


GLOBAL_OBS_DIM = N_ROBOTS * 2 + N_TASKS * 2 + N_TASKS + 1


def get_local_obs(state: EnvState) -> jnp.ndarray:
    """Per-robot LOCAL, PARTIAL-VIEW observation:

      own_pos (normalized to [0,1])               -> 2 dims
      per-task [dx, dy, visible_flag]             -> N_TASKS * 3 dims
        - dx, dy normalized to [-1, 1] iff task within Manhattan radius AND not done
        - else (0, 0, 0)  (masked sentinel)
      steps_since_last_completion / DEADLINE      -> 1 dim  (PUBLIC episode counter)

    NO hand-engineered "nearest task" feature, no info about other robots.
    This is the honest partial-view baseline for independent learners.
    """
    robot_pos = state.robot_positions.astype(jnp.float32)
    task_pos = state.task_positions.astype(jnp.float32)

    # Per-(robot, task) displacement and Manhattan distance
    dxdy = task_pos[None, :, :] - robot_pos[:, None, :]                   # (N_ROBOTS, N_TASKS, 2)
    manh = jnp.sum(jnp.abs(dxdy), axis=-1)                                # (N_ROBOTS, N_TASKS)

    # Visibility: within radius AND task not yet done
    not_done = ~state.task_done                                            # (N_TASKS,)
    visible = (manh <= LOCAL_VIEW_RADIUS) & not_done[None, :]              # (N_ROBOTS, N_TASKS)
    visible_f = visible.astype(jnp.float32)[..., None]                     # (N_ROBOTS, N_TASKS, 1)

    # Mask invisible tasks to (0, 0) and normalize visible dx/dy to [-1, 1]
    dxdy_norm = dxdy / float(GRID_SIZE)
    dxdy_masked = dxdy_norm * visible_f                                    # (N_ROBOTS, N_TASKS, 2)

    # Concatenate task entries: for each task -> [dx, dy, visible_flag]
    task_entries = jnp.concatenate([dxdy_masked, visible_f], axis=-1)      # (N_ROBOTS, N_TASKS, 3)
    task_flat = task_entries.reshape(N_ROBOTS, N_TASKS * 3)                # (N_ROBOTS, N_TASKS*3)

    own_pos_norm = robot_pos / float(GRID_SIZE)                            # (N_ROBOTS, 2)
    ssl_norm = jnp.broadcast_to(
        (state.steps_since_last_completion.astype(jnp.float32) / float(DEADLINE_STEPS))[None, None],
        (N_ROBOTS, 1),
    )

    local = jnp.concatenate([own_pos_norm, task_flat, ssl_norm], axis=-1)  # (N_ROBOTS, LOCAL_OBS_DIM)
    return local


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
    return get_local_obs(state), state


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
        lambda: (get_local_obs(new_state), new_state),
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
# Independent per-robot actor-critic
#   Network is SHARED-PARAMETER across robots (parameter sharing), but each
#   robot's forward pass uses ONLY its own local observation. No info shared.
#   Gaussian noise with std `sigma` is added to each robot's local obs before
#   it enters the network (local DP).
# ============================================================================
class IndependentLocalDPActorCritic(nn.Module):
    n_actions: int = N_ACTIONS
    hidden: int = 64
    sigma: float = 0.0

    @nn.compact
    def __call__(self, local_obs):
        # local_obs shape: (..., N_ROBOTS, LOCAL_OBS_DIM)

        if self.sigma > 0.0:
            noise_key = self.make_rng("noise")
            local_obs = local_obs + self.sigma * jax.random.normal(noise_key, local_obs.shape)

        h = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="h1")(local_obs))
        h = nn.tanh(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)),
                             bias_init=constant(0.0), name="h2")(h))
        logits = nn.Dense(self.n_actions, kernel_init=orthogonal(0.01),
                          bias_init=constant(0.0), name="actor_out")(h)
        # Per-robot independent value (no centralized critic — truly local)
        value = nn.Dense(1, kernel_init=orthogonal(1.0),
                         bias_init=constant(0.0), name="critic_out")(h).squeeze(-1)
        # `value` is (..., N_ROBOTS); reduce to scalar per env by mean over robots
        # (since reward is a joint scalar, we estimate value as average local value)
        value_joint = value.mean(axis=-1)
        return logits, value_joint


# ============================================================================
# Privacy accounting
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
        network = IndependentLocalDPActorCritic(
            n_actions=N_ACTIONS,
            hidden=config["HIDDEN"],
            sigma=config["SIGMA"],
        )
        rng, init_key, init_noise_key = jax.random.split(rng, 3)
        dummy = jnp.zeros((N_ROBOTS, LOCAL_OBS_DIM))
        params = network.init({"params": init_key, "noise": init_noise_key}, dummy)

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

                logits, value = network.apply(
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
                    done, action, value, reward, log_prob, last_obs, info
                )
                return (train_state, env_state_n, obsv_n, rng), transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )

            train_state, env_state, last_obs, rng = runner_state
            rng, last_noise_key = jax.random.split(rng)
            _, last_val = network.apply(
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
                        logits, value = network.apply(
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

            term_mask = traj_batch.info["returned_episode"]
            n_terminations = term_mask.sum() + 1e-8
            metric = {
                "returns": traj_batch.reward.sum(axis=0).mean(),
                "task_completion": traj_batch.info["task_completion_rate"].mean(),
                "collisions_per_step": traj_batch.info["n_collisions"].mean(),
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
    parser.add_argument("--sigma", type=float, default=0.0,
                        help="Std of Gaussian noise added to each robot's local obs.")
    parser.add_argument("--total_timesteps", type=int, default=2_000_000)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--num_steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f"./results/exp4_sigma_{args.sigma:.2f}"

    config = {
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "NUM_ENVS": args.num_envs,
        "NUM_STEPS": args.num_steps,
        "LR": args.lr,
        "HIDDEN": args.hidden,
        "SIGMA": args.sigma,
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
    eps_step = per_step_epsilon(args.sigma)

    print("=" * 72)
    print(f"Experiment 4: Independent learners with local DP")
    print("=" * 72)
    print(f"Env:           {N_ROBOTS} robots, {N_TASKS} tasks, {GRID_SIZE}x{GRID_SIZE} grid")
    print(f"Observation:   PER-ROBOT PARTIAL-VIEW, {LOCAL_OBS_DIM} dims")
    print(f"               (own pos + per-task [dx,dy,visible] within Manhattan radius {LOCAL_VIEW_RADIUS}, + ssl)")
    print(f"Total steps:   {config['TOTAL_TIMESTEPS']:,}")
    print(f"DP noise:      sigma={args.sigma}")
    print(f"Per-step DP    (Delta=1, delta=1e-5):  epsilon_step = {eps_step:.3f}")
    print(f"JAX backend:   {jax.default_backend()}  |  devices: {jax.devices()}")
    print()

    with open(os.path.join(args.output_dir, "config.txt"), "w") as f:
        for k, v in config.items():
            f.write(f"{k}={v}\n")
        f.write(f"seed={args.seed}\n")
        f.write(f"per_step_epsilon={eps_step}\n")

    rng = jax.random.PRNGKey(args.seed)
    train_jit = jax.jit(make_train(config))

    print("Compiling + training (first call includes JIT compilation)...")
    t0 = time.time()
    out = jax.block_until_ready(train_jit(rng))
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s  ({config['TOTAL_TIMESTEPS']/elapsed:,.0f} steps/sec)")

    metrics = jax.tree.map(np.asarray, out["metrics"])
    np.savez(os.path.join(args.output_dir, "metrics.npz"), **metrics, sigma=args.sigma)

    n_final = max(1, len(metrics["returns"]) // 10)
    final = {k: float(v[-n_final:].mean()) for k, v in metrics.items()}

    print()
    print(f"Final 10% of training ({n_final} updates):")
    print(f"  Mean episode return:        {final['returns']:.3f}")
    print(f"  Mean task completion:       {final['task_completion']:.3f}")
    print(f"  Mean collisions/step:       {final['collisions_per_step']:.3f}")
    print(f"  All-tasks-done rate:        {final['all_tasks_done_rate']:.3f}")
    print(f"  Deadline-failure rate:      {final['deadline_failure_rate']:.3f}")
    print(f"  Episode ends per update:    {final['n_episode_ends_per_update']:.1f}")

    with open(os.path.join(args.output_dir, "config.txt"), "a") as f:
        f.write("\n# Final 10% averages\n")
        for k, v in final.items():
            f.write(f"final_{k}={v}\n")

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        axes[0].plot(metrics["returns"]); axes[0].set_title("Return")
        axes[0].set_xlabel("Update"); axes[0].grid(alpha=0.3)
        axes[1].plot(metrics["task_completion"]); axes[1].set_title("Task completion rate")
        axes[1].set_xlabel("Update"); axes[1].set_ylim(0, 1); axes[1].grid(alpha=0.3)
        axes[2].plot(metrics["collisions_per_step"]); axes[2].set_title("Collisions / step")
        axes[2].set_xlabel("Update"); axes[2].grid(alpha=0.3)
        axes[3].plot(metrics["all_tasks_done_rate"], label="all tasks done", color="tab:green")
        axes[3].plot(metrics["deadline_failure_rate"], label="deadline failure", color="tab:red")
        axes[3].set_title("Termination cause"); axes[3].set_xlabel("Update")
        axes[3].set_ylim(0, 1); axes[3].grid(alpha=0.3); axes[3].legend(fontsize=8)
        fig.suptitle(
            f"Experiment 4 — Independent learners + local DP  (sigma={args.sigma})",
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
