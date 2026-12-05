from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym


@dataclass
class EnvState:
    observations: tuple[Any, ...]
    step_count: int
    episode_return: float
    episode_deliveries: float
    episode_steps: int


def _strip_inactive_rware_messages(value: Any) -> Any:
    """Remove the upstream RWARE ``local_message`` artifact when messaging is disabled.

    RWARE 2.0.0 dictionary observations can include a ``local_message`` key in
    sensor dictionaries even when ``msg_bits=0``, while the declared Gymnasium
    observation space omits that key. This is an upstream observation-contract
    inconsistency. The paper does not use RWARE's built-in communication channel,
    so the only scientifically valid behavior is to disable that channel and remove
    the inactive field before our context extractor sees the observation.
    """
    if isinstance(value, dict):
        return {
            key: _strip_inactive_rware_messages(item)
            for key, item in value.items()
            if key != "local_message"
        }
    if isinstance(value, tuple):
        return tuple(_strip_inactive_rware_messages(item) for item in value)
    if isinstance(value, list):
        return [_strip_inactive_rware_messages(item) for item in value]
    return value


def sanitize_observations(observations: Any) -> tuple[Any, ...]:
    """Return the observation tuple used by all experiment code.

    The sanitization does not alter any state variable used by this paper. It only
    removes RWARE's inactive built-in message field, which is outside our method.
    """
    return tuple(_strip_inactive_rware_messages(obs) for obs in observations)


def make_rware_env(cfg: dict[str, Any], seed: int | None = None):
    try:
        import rware  # noqa: F401
        from rware.warehouse import ObservationType, RewardType
    except ImportError as exc:
        raise RuntimeError(
            "RWARE is not installed. Install requirements.txt before running experiments."
        ) from exc

    env_cfg = cfg["environment"]
    if env_cfg.get("reward_type") != "global":
        raise ValueError("Delivery throughput requires RWARE global reward")
    if bool(env_cfg.get("normalised_coordinates", True)):
        raise ValueError("Use raw coordinates; context extraction normalizes exactly once")
    if int(env_cfg["max_inactivity_steps"]) < int(env_cfg["max_steps"]):
        raise ValueError("Fixed public episode horizon requires inactivity limit >= max_steps")
    msg_bits = int(env_cfg.get("msg_bits", 0))
    if msg_bits != 0:
        raise ValueError(
            "environment.msg_bits must remain 0. This paper evaluates its own clipped "
            "context communication channel and must not activate RWARE's built-in "
            "message channel as an uncontrolled information path."
        )

    observation_type = {
        "dict": ObservationType.DICT,
        "flattened": ObservationType.FLATTENED,
        "image": ObservationType.IMAGE,
        "image_dict": ObservationType.IMAGE_DICT,
    }[str(env_cfg.get("observation_type", "dict")).lower()]
    reward_type = {
        "global": RewardType.GLOBAL,
        "individual": RewardType.INDIVIDUAL,
        "two_stage": RewardType.TWO_STAGE,
    }[str(env_cfg.get("reward_type", "global")).lower()]

    kwargs = {
        "sensor_range": int(env_cfg["sensor_range"]),
        "request_queue_size": int(env_cfg["request_queue_size"]),
        "max_steps": int(env_cfg["max_steps"]),
        "max_inactivity_steps": int(env_cfg["max_inactivity_steps"]),
        "reward_type": reward_type,
        "observation_type": observation_type,
        "normalised_coordinates": bool(env_cfg.get("normalised_coordinates", True)),
        "msg_bits": msg_bits,
    }

    # RWARE 2.0.0 has a known dictionary-observation contract inconsistency when
    # msg_bits=0: reset observations may contain an inactive ``local_message`` key
    # that is absent from observation_space. Gymnasium's PassiveEnvChecker rejects
    # the reset before our code can sanitize it. We therefore disable only the
    # upstream passive checker and immediately apply our explicit sanitization and
    # P0 context-contract checks. Environment dynamics and observations used by the
    # method are otherwise unchanged.
    env = gym.make(str(env_cfg["id"]), disable_env_checker=True, **kwargs)
    if seed is not None:
        env.reset(seed=int(seed))
    return env


def grid_shape(env) -> tuple[int, int]:
    raw = env.unwrapped
    shape = tuple(int(x) for x in raw.grid_size)
    if len(shape) != 2:
        raise ValueError(f"Unexpected RWARE grid shape: {shape}")
    return shape


def n_agents(env) -> int:
    raw = env.unwrapped
    return int(raw.n_agents)


def n_actions(env) -> int:
    space = env.action_space
    if hasattr(space, "spaces"):
        first = space.spaces[0]
    else:
        first = space[0]
    if hasattr(first, "n"):
        return int(first.n)
    raise TypeError(f"Unsupported RWARE action space: {space}")


def reset_env(env, seed: int | None = None) -> tuple[Any, ...]:
    obs, _ = env.reset(seed=seed)
    return sanitize_observations(obs)


def step_env(env, actions: list[int]):
    obs, rewards, terminated, truncated, info = env.step(tuple(int(a) for a in actions))
    done = bool(terminated or truncated)
    return sanitize_observations(obs), list(float(x) for x in rewards), done, info
