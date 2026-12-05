from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .contexts import LAYER_NAMES


@dataclass(frozen=True)
class PrivacyReport:
    total_rho_per_release: float
    window_releases: int
    total_rho_window: float
    delta: float
    epsilon_window: float
    layer_rhos: dict[str, float]
    layer_sigmas: dict[str, float]
    layer_sensitivities: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_rho_per_release": self.total_rho_per_release,
            "window_releases": self.window_releases,
            "total_rho_window": self.total_rho_window,
            "delta": self.delta,
            "epsilon_window": self.epsilon_window,
            "layer_rhos": self.layer_rhos,
            "layer_sigmas": self.layer_sigmas,
            "layer_sensitivities": self.layer_sensitivities,
        }


def validate_fractions(fractions: dict[str, float], atol: float = 1e-8) -> dict[str, float]:
    missing = [name for name in LAYER_NAMES if name not in fractions]
    if missing:
        raise ValueError(f"Allocation is missing layers: {missing}")
    values = {name: float(fractions[name]) for name in LAYER_NAMES}
    if any(value <= 0.0 for value in values.values()):
        raise ValueError(f"Every privacy allocation fraction must be positive: {values}")
    total = sum(values.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=atol):
        raise ValueError(f"Privacy allocation fractions must sum to 1, got {total}")
    return values


def replacement_sensitivity(clip_norm: float) -> float:
    clip_norm = float(clip_norm)
    if not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("clip_norm must be positive")
    return 2.0 * clip_norm


def sigma_from_rho(sensitivity: float, rho: float) -> float:
    sensitivity = float(sensitivity)
    rho = float(rho)
    if not math.isfinite(sensitivity) or sensitivity <= 0.0:
        raise ValueError("sensitivity must be positive")
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError("rho must be positive")
    return sensitivity / math.sqrt(2.0 * rho)


def rho_from_sigma(sensitivity: float, sigma: float) -> float:
    sensitivity = float(sensitivity)
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if not math.isfinite(sensitivity) or sensitivity <= 0.0:
        raise ValueError("sensitivity must be finite and positive")
    return (sensitivity / sigma) ** 2 / 2.0


def rho_from_epsilon_zcdp(epsilon: float, delta: float) -> float:
    """Invert the standard zCDP to (epsilon, delta)-DP conversion.

    For epsilon = rho + 2*sqrt(rho*log(1/delta)), let x=sqrt(rho).
    The positive solution is x = sqrt(log(1/delta)+epsilon)-sqrt(log(1/delta)).
    """
    epsilon = float(epsilon)
    delta = float(delta)
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be non-negative")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    if epsilon == 0.0:
        return 0.0
    log_term = math.log(1.0 / delta)
    root = epsilon / (math.sqrt(log_term + epsilon) + math.sqrt(log_term))
    return root * root


def per_release_rho_from_window_epsilon(epsilon: float, delta: float, window_releases: int) -> float:
    window_releases = int(window_releases)
    if window_releases <= 0:
        raise ValueError("window_releases must be positive")
    return rho_from_epsilon_zcdp(epsilon, delta) / float(window_releases)


def epsilon_from_zcdp(rho: float, delta: float) -> float:
    rho = float(rho)
    delta = float(delta)
    if not math.isfinite(rho) or rho < 0.0:
        raise ValueError("rho must be non-negative")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    if rho == 0.0:
        return 0.0
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def privacy_report(
    total_rho_per_release: float,
    fractions: dict[str, float],
    clip_norms: dict[str, float],
    delta: float,
    window_releases: int,
) -> PrivacyReport:
    total_rho_per_release = float(total_rho_per_release)
    if not math.isfinite(total_rho_per_release) or total_rho_per_release <= 0.0:
        raise ValueError("total_rho_per_release must be positive")
    if int(window_releases) <= 0:
        raise ValueError("window_releases must be positive")
    fractions = validate_fractions(fractions)

    sensitivities = {
        layer: replacement_sensitivity(float(clip_norms[layer]))
        for layer in LAYER_NAMES
    }
    layer_rhos = {
        layer: total_rho_per_release * fractions[layer] for layer in LAYER_NAMES
    }
    layer_sigmas = {
        layer: sigma_from_rho(sensitivities[layer], layer_rhos[layer])
        for layer in LAYER_NAMES
    }
    total_window = total_rho_per_release * int(window_releases)
    epsilon = epsilon_from_zcdp(total_window, float(delta))
    return PrivacyReport(
        total_rho_per_release=total_rho_per_release,
        window_releases=int(window_releases),
        total_rho_window=total_window,
        delta=float(delta),
        epsilon_window=epsilon,
        layer_rhos=layer_rhos,
        layer_sigmas=layer_sigmas,
        layer_sensitivities=sensitivities,
    )


def l2_clip(x: torch.Tensor, radius: float, eps: float = 1e-12) -> torch.Tensor:
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be positive")
    norms = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
    scale = torch.clamp(radius / torch.clamp(norms, min=eps), max=1.0)
    return x * scale


def allocation_for_progress(
    privacy_cfg: dict[str, Any],
    progress: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return per-environment allocation fractions with shape [E, 3].

    Random scheduling is independent of private data. Contextual scheduling in the
    default package uses public episode progress only. Private-data-dependent
    scheduling requires a separate privacy analysis and is intentionally absent.
    """

    mode = str(privacy_cfg.get("allocation_mode", "uniform"))
    n_envs = int(np.asarray(progress).size)

    def row(mapping: dict[str, float]) -> np.ndarray:
        checked = validate_fractions(mapping)
        return np.asarray([checked[name] for name in LAYER_NAMES], dtype=np.float32)

    if mode == "uniform":
        base = row({name: 1.0 / len(LAYER_NAMES) for name in LAYER_NAMES})
        return np.repeat(base[None, :], n_envs, axis=0)

    if mode in {"static", "derived"}:
        base = row(privacy_cfg["allocation_fractions"])
        return np.repeat(base[None, :], n_envs, axis=0)

    if mode == "random":
        candidates = [row(x) for x in privacy_cfg["random_allocations"]]
        probs = np.asarray(privacy_cfg["random_probabilities"], dtype=np.float64)
        probs = probs / probs.sum()
        indices = rng.choice(len(candidates), size=n_envs, p=probs)
        return np.stack([candidates[int(idx)] for idx in indices], axis=0)

    if mode == "contextual_public":
        early = row(privacy_cfg["contextual_early"])
        late = row(privacy_cfg["contextual_late"])
        threshold = float(privacy_cfg["contextual_public_progress_threshold"])
        progress = np.asarray(progress, dtype=np.float32).reshape(-1)
        return np.stack([late if p >= threshold else early for p in progress], axis=0)

    raise ValueError(f"Unknown privacy allocation mode: {mode}")


def layer_sigmas_tensor(
    total_rho_per_release: float,
    fractions: torch.Tensor,
    clip_norms: dict[str, float],
) -> dict[str, torch.Tensor]:
    """Convert [B, 3] allocation fractions into one sigma per batch and layer."""
    if fractions.ndim != 2 or fractions.shape[-1] != len(LAYER_NAMES):
        raise ValueError(f"Expected fractions [B, 3], got {tuple(fractions.shape)}")
    if not math.isfinite(total_rho_per_release) or total_rho_per_release <= 0:
        raise ValueError("total rho must be finite and positive")
    if not torch.isfinite(fractions).all() or not (fractions > 0).all():
        raise ValueError("fractions must be finite and positive")
    if not torch.allclose(fractions.sum(-1), torch.ones_like(fractions[:, 0]), atol=1e-6, rtol=0):
        raise ValueError("fractions must sum to one")
    sigmas: dict[str, torch.Tensor] = {}
    for idx, layer in enumerate(LAYER_NAMES):
        rho = fractions[:, idx] * float(total_rho_per_release)
        if not torch.isfinite(rho).all() or not (rho > 0).all():
            raise ValueError("rho is outside the representable positive range")
        delta_l = replacement_sensitivity(float(clip_norms[layer]))
        sigmas[layer] = float(delta_l) / torch.sqrt(2.0 * rho)
    return sigmas
