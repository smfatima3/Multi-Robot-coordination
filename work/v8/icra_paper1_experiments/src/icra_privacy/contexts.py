from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import Any

import numpy as np


LAYER_NAMES = ("global", "zone", "individual")


@dataclass(frozen=True)
class ContextDimensions:
    global_dim: int
    zone_dim: int
    individual_dim: int

    def as_dict(self) -> dict[str, int]:
        return {
            "global": self.global_dim,
            "zone": self.zone_dim,
            "individual": self.individual_dim,
        }


def _scalar(value: Any) -> float:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    return float(arr[0]) if arr.size else 0.0


def _one_hot_direction(value: Any) -> np.ndarray:
    idx = int(np.asarray(value).reshape(-1)[0])
    out = np.zeros(4, dtype=np.float32)
    if idx < 0 or idx >= 4:
        raise ValueError(f"Unexpected direction index: {idx}")
    out[idx] = 1.0
    return out


def _sensor_features(sensor: dict[str, Any]) -> tuple[float, float, float, np.ndarray]:
    has_agent = _scalar(sensor.get("has_agent", 0.0))
    has_shelf = _scalar(sensor.get("has_shelf", 0.0))
    requested = _scalar(sensor.get("shelf_requested", 0.0))
    direction = np.zeros(4, dtype=np.float32)
    if has_agent > 0.5:
        direction = _one_hot_direction(sensor.get("direction", 0))
    return has_agent, has_shelf, requested, direction


def extract_agent_context(
    obs: dict[str, Any],
    progress: float,
    grid_shape: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    if "self" not in obs or "sensors" not in obs:
        raise ValueError(
            "Expected RWARE dictionary observations. Configure observation_type: dict."
        )

    self_obs = obs["self"]
    location = np.asarray(self_obs["location"], dtype=np.float32).reshape(2)
    if grid_shape is not None:
        height, width = int(grid_shape[0]), int(grid_shape[1])
        if height <= 1 or width <= 1:
            raise ValueError(f"Invalid grid shape: {grid_shape}")
        location = np.asarray(
            [location[0] / float(width - 1), location[1] / float(height - 1)],
            dtype=np.float32,
        )
    carrying = np.asarray([_scalar(self_obs["carrying_shelf"])], dtype=np.float32)
    direction = _one_hot_direction(self_obs["direction"])
    highway = np.asarray([_scalar(self_obs["on_highway"])], dtype=np.float32)
    individual = np.concatenate([location, carrying, direction, highway]).astype(np.float32)

    sensors = list(obs["sensors"])
    side = isqrt(len(sensors))
    if side * side != len(sensors):
        raise ValueError(f"Sensor count {len(sensors)} is not a square grid")

    agent_total = 0.0
    shelf_total = 0.0
    request_total = 0.0
    direction_total = np.zeros(4, dtype=np.float32)

    quadrant_sums = np.zeros((4, 3), dtype=np.float32)
    quadrant_counts = np.zeros(4, dtype=np.float32)
    center = side // 2

    for idx, sensor in enumerate(sensors):
        y, x = divmod(idx, side)
        has_agent, has_shelf, requested, sensor_direction = _sensor_features(sensor)
        agent_total += has_agent
        shelf_total += has_shelf
        request_total += requested
        direction_total += sensor_direction

        dx = x - center
        dy = y - center
        qx = 0 if dx <= 0 else 1
        qy = 0 if dy <= 0 else 1
        q = qy * 2 + qx
        quadrant_sums[q] += np.asarray([has_agent, has_shelf, requested], dtype=np.float32)
        quadrant_counts[q] += 1.0

    n_cells = float(max(len(sensors), 1))
    if agent_total > 0.0:
        direction_hist = direction_total / float(agent_total)
    else:
        direction_hist = direction_total

    global_summary = np.concatenate(
        [
            np.asarray(
                [agent_total / n_cells, shelf_total / n_cells, request_total / n_cells],
                dtype=np.float32,
            ),
            direction_hist.astype(np.float32),
            np.asarray([float(progress)], dtype=np.float32),
        ]
    )

    zone_parts: list[np.ndarray] = []
    for q in range(4):
        denom = float(max(quadrant_counts[q], 1.0))
        zone_parts.append((quadrant_sums[q] / denom).astype(np.float32))
    zone = np.concatenate(zone_parts)

    return {
        "global": global_summary.astype(np.float32),
        "zone": zone.astype(np.float32),
        "individual": individual.astype(np.float32),
    }


def extract_contexts(
    observations: tuple[dict[str, Any], ...],
    progress: float,
    grid_shape: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    per_agent = [extract_agent_context(obs, progress, grid_shape=grid_shape) for obs in observations]
    return {
        layer: np.stack([row[layer] for row in per_agent], axis=0)
        for layer in LAYER_NAMES
    }


def infer_context_dimensions(
    observations: tuple[dict[str, Any], ...],
    grid_shape: tuple[int, int] | None = None,
) -> ContextDimensions:
    contexts = extract_contexts(observations, progress=0.0, grid_shape=grid_shape)
    return ContextDimensions(
        global_dim=int(contexts["global"].shape[-1]),
        zone_dim=int(contexts["zone"].shape[-1]),
        individual_dim=int(contexts["individual"].shape[-1]),
    )
