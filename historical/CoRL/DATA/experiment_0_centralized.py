"""
Experiment 0: No-privacy centralized coordination baseline.

Paper 1, Sub-experiment 0.

A single centralized actor-critic observes the full state of a 5-robot warehouse
and outputs joint actions for all robots. Establishes the utility upper bound
that later experiments (hierarchical alignment, +privacy) compare against.

Run:
    python experiment_0_centralized.py
    python experiment_0_centralized.py --total_timesteps 2000000 --seed 0

Outputs (saved to ./results/exp0/):
    metrics.npz         - per-update arrays: returns, task_completion, collisions
    training_curves.png - 3-panel plot of training progress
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
# Environment constants
# ============================================================================
GRID_SIZE = 10
N_ROBOTS = 5
N_TASKS = 10
MAX_STEPS = 200
N_ACTIONS = 5  # 0:up, 1:down, 2:left, 3:right, 4:stay

ACTION_DELTAS = jnp.array(
    [[0, 1], [0, -1], [-1, 0], [1, 0], [0, 0]], dtype=jnp.int32
)

OBS_DIM = N_ROBOTS * 2 + N_TASKS * 2 + N_TASKS

REWARD_TASK = 5.0
REWARD_COLLISION = -0.1
REWARD_STEP_AFTER_FIRST = -0.005   # applied only after first task completed (Reading B)
DEADLINE_STEPS = 100                # max steps between successive task completions (Option 2, every task)


# ============================================================================
# Warehouse environment (functional, JIT-compatible)
# ============================================================================
class EnvState(NamedTuple):
    robot_positions: jnp.ndarray         # (N_ROBOTS, 2) int
    task_positions: jnp.ndarray          # (N_TASKS, 2) int
    task_done: jnp.ndarray               # (N_TASKS,) bool
    step: jnp.ndarray                    # scalar int
    first_task_completed: jnp.ndarray    # scalar bool
    steps_since_last_completion: jnp.ndarray  # scalar int (resets to 0 on each completion)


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
    # Apply actions
    deltas = ACTION_DELTAS[actions]                  # (N_ROBOTS, 2)
    new_positions = state.robot_positions + deltas
    new_positions = jnp.clip(new_positions, 0, GRID_SIZE - 1)

    # Collisions: pairs of robots in the same cell
    diffs = new_positions[:, None, :] - new_positions[None, :, :]  # (N, N, 2)
    same_pos = jnp.all(diffs == 0, axis=-1)
    same_pos = same_pos & (~jnp.eye(N_ROBOTS, dtype=jnp.bool_))
    collision_per_robot = jnp.any(same_pos, axis=-1)
    n_collisions = jnp.sum(collision_per_robot) / 2.0

    # Task completion: robot reaches a not-yet-done task position
    robot_at_task = jnp.all(
        new_positions[:, None, :] == state.task_positions[None, :, :], axis=-1
    )  # (N_ROBOTS, N_TASKS)
    task_visited = jnp.any(robot_at_task, axis=0)        # (N_TASKS,)
    newly_completed = task_visited & (~state.task_done)
    new_task_done = state.task_done | task_visited
    n_completed = jnp.sum(newly_completed).astype(jnp.float32)
    any_completed_this_step = n_completed > 0

    # Update bookkeeping state
    new_first_task_completed = state.first_task_completed | any_completed_this_step
    new_steps_since = jnp.where(
        any_completed_this_step,
        jnp.int32(0),
        state.steps_since_last_completion + 1,
    )

    # Reward (Reading B): step penalty applies only AFTER first task already completed
    step_penalty = jnp.where(
        state.first_task_completed, REWARD_STEP_AFTER_FIRST * N_ROBOTS, 0.0
    )
    reward = (
        REWARD_TASK * n_completed
        + REWARD_COLLISION * n_collisions
        + step_penalty
    )

    # Termination
    new_step = state.step + 1
    all_done = jnp.all(new_task_done)
    timeout = new_step >= MAX_STEPS
    # Deadline failure (Option 2, every task): no completion within DEADLINE_STEPS steps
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

    # Auto-reset on done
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
# Centralized actor-critic network
# ============================================================================
class CentralizedActorCritic(nn.Module):
    n_robots: int
    n_actions: int
    hidden: int = 64

    @nn.compact
    def __call__(self, x):
        # Actor
        a = nn.Dense(
            self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        a = nn.tanh(a)
        a = nn.Dense(
            self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(a)
        a = nn.tanh(a)
        logits = nn.Dense(
            self.n_robots * self.n_actions,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(a)
        logits = logits.reshape(*x.shape[:-1], self.n_robots, self.n_actions)

        # Critic (centralized: sees joint state)
        c = nn.Dense(
            self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        c = nn.tanh(c)
        c = nn.Dense(
            self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(c)
        c = nn.tanh(c)
        value = nn.Dense(
            1, kernel_init=orthogonal(1.0), bias_init=constant(0.0)
        )(c).squeeze(-1)

        return logits, value


# ============================================================================
# PPO training (PureJaxRL pattern, end-to-end JIT)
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
        network = CentralizedActorCritic(
            n_robots=N_ROBOTS, n_actions=N_ACTIONS, hidden=config["HIDDEN"]
        )
        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(OBS_DIM)
        params = network.init(_rng, init_x)

        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=config["LR"], eps=1e-5),
            )
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        # Parallel envs
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env_reset)(reset_rng)

        def _update_step(runner_state, _):
            # ---------- 1. Collect trajectory ----------
            def _env_step(runner_state, _):
                train_state, env_state, last_obs, rng = runner_state
                rng, _rng = jax.random.split(rng)

                logits, value = network.apply(train_state.params, last_obs)
                pi = distrax.Categorical(logits=logits)
                action = pi.sample(seed=_rng)               # (NUM_ENVS, N_ROBOTS)
                log_prob = pi.log_prob(action).sum(axis=-1) # (NUM_ENVS,)

                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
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

            # ---------- 2. GAE ----------
            train_state, env_state, last_obs, rng = runner_state
            _, last_val = network.apply(train_state.params, last_obs)

            def _gae(traj_batch, last_val):
                def _step(carry, transition):
                    gae, next_value = carry
                    done, value, reward = (
                        transition.done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _step,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _gae(traj_batch, last_val)

            # ---------- 3. PPO update ----------
            def _update_epoch(update_state, _):
                def _update_minibatch(train_state, batch):
                    traj_mb, adv_mb, tgt_mb = batch

                    def _loss(params, traj_mb, gae, tgt):
                        logits, value = network.apply(params, traj_mb.obs)
                        pi = distrax.Categorical(logits=logits)
                        log_prob = pi.log_prob(traj_mb.action).sum(axis=-1)

                        # Value loss (clipped)
                        v_clipped = traj_mb.value + (value - traj_mb.value).clip(
                            -config["CLIP_EPS"], config["CLIP_EPS"]
                        )
                        v_loss = 0.5 * jnp.maximum(
                            (value - tgt) ** 2, (v_clipped - tgt) ** 2
                        ).mean()

                        # Actor loss (PPO clip)
                        ratio = jnp.exp(log_prob - traj_mb.log_prob)
                        gae_n = (gae - gae.mean()) / (gae.std() + 1e-8)
                        a_loss = -jnp.minimum(
                            ratio * gae_n,
                            jnp.clip(
                                ratio, 1 - config["CLIP_EPS"], 1 + config["CLIP_EPS"]
                            )
                            * gae_n,
                        ).mean()

                        entropy = pi.entropy().sum(axis=-1).mean()
                        total = a_loss + config["VF_COEF"] * v_loss - config["ENT_COEF"] * entropy
                        return total, (a_loss, v_loss, entropy)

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
                train_state, info = jax.lax.scan(_update_minibatch, train_state, mbs)
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, info

            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, _ = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            rng = update_state[-1]

            # ---------- 4. Metrics ----------
            # task_completion: averaged over all steps (running fraction of tasks done in current episode)
            # all_tasks_done_rate: fraction of terminating steps that ended with all tasks done
            # deadline_failure_rate: fraction of terminating steps that ended on deadline failure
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
    parser.add_argument("--total_timesteps", type=int, default=1_000_000)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--num_steps", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./results/exp0")
    args = parser.parse_args()

    config = {
        "TOTAL_TIMESTEPS": args.total_timesteps,
        "NUM_ENVS": args.num_envs,
        "NUM_STEPS": args.num_steps,
        "LR": args.lr,
        "HIDDEN": args.hidden,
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
    print("Experiment 0: Centralized Coordination Baseline (no privacy)")
    print("=" * 70)
    print(f"Env:           {N_ROBOTS} robots, {N_TASKS} tasks, {GRID_SIZE}x{GRID_SIZE} grid")
    print(f"Total steps:   {config['TOTAL_TIMESTEPS']:,}")
    print(f"Parallel envs: {config['NUM_ENVS']}  |  steps/env: {config['NUM_STEPS']}")
    print(f"JAX backend:   {jax.default_backend()}  |  devices: {jax.devices()}")
    print()

    # Save config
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
    print(f"  All-tasks-done rate:        {metrics['all_tasks_done_rate'][-n_final:].mean():.3f}")
    print(f"  Deadline-failure rate:      {metrics['deadline_failure_rate'][-n_final:].mean():.3f}")
    print(f"  Episode ends per update:    {metrics['n_episode_ends_per_update'][-n_final:].mean():.1f}")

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
        axes[3].set_title("Termination cause (of ended episodes)")
        axes[3].set_xlabel("Update"); axes[3].set_ylim(0, 1)
        axes[3].grid(alpha=0.3); axes[3].legend(fontsize=8)
        fig.suptitle("Experiment 0 — Centralized Baseline", fontsize=13)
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
