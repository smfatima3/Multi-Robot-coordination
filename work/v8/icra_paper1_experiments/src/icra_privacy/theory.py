from __future__ import annotations

import math
from typing import Mapping

from .contexts import LAYER_NAMES


def allocation_objective(
    layer_rhos: Mapping[str, float],
    utility_slopes: Mapping[str, float],
    sensitivities: Mapping[str, float],
) -> float:
    """Evaluate the local surrogate loss sum_l s_l Delta_l^2 / (2 rho_l).

    This objective is valid only under the empirically tested local approximation
    L_l approximately s_l sigma_l^2 with s_l > 0.
    """
    total = 0.0
    for layer in LAYER_NAMES:
        rho = float(layer_rhos[layer])
        slope = float(utility_slopes[layer])
        delta = float(sensitivities[layer])
        if rho <= 0.0:
            raise ValueError(f"rho for {layer} must be positive")
        if slope <= 0.0:
            raise ValueError(f"utility slope for {layer} must be positive")
        if delta <= 0.0:
            raise ValueError(f"sensitivity for {layer} must be positive")
        total += slope * delta * delta / (2.0 * rho)
    return float(total)


def optimal_rho_allocation(
    total_rho: float,
    utility_slopes: Mapping[str, float],
    sensitivities: Mapping[str, float],
) -> dict[str, float]:
    """Unique minimizer of the local surrogate under a fixed positive rho budget.

    For s_l > 0, Delta_l > 0 and R > 0, minimize
        sum_l s_l Delta_l^2 / (2 rho_l)
    subject to rho_l > 0 and sum_l rho_l = R.

    The unique optimum is
        rho_l = R * Delta_l * sqrt(s_l) / sum_k Delta_k * sqrt(s_k).
    """
    total_rho = float(total_rho)
    if total_rho <= 0.0:
        raise ValueError("total_rho must be positive")

    scores: dict[str, float] = {}
    for layer in LAYER_NAMES:
        slope = float(utility_slopes[layer])
        delta = float(sensitivities[layer])
        if slope <= 0.0:
            raise ValueError(f"utility slope for {layer} must be positive")
        if delta <= 0.0:
            raise ValueError(f"sensitivity for {layer} must be positive")
        scores[layer] = delta * math.sqrt(slope)

    denom = sum(scores.values())
    if denom <= 0.0 or not math.isfinite(denom):
        raise ValueError("invalid allocation normalizer")
    result = {layer: total_rho * scores[layer] / denom for layer in LAYER_NAMES}

    if not math.isclose(sum(result.values()), total_rho, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("internal allocation sum check failed")
    return result


def optimal_allocation_fractions(
    utility_slopes: Mapping[str, float],
    sensitivities: Mapping[str, float],
) -> dict[str, float]:
    """Return the theorem-optimal fractions, independent of total rho."""
    allocation = optimal_rho_allocation(1.0, utility_slopes, sensitivities)
    return {layer: float(allocation[layer]) for layer in LAYER_NAMES}


def matched_budget_epsilon(total_rho_per_release: float, window_releases: int, delta: float) -> float:
    """Closed form zCDP to approximate-DP conversion for a fixed release window."""
    total_rho_per_release = float(total_rho_per_release)
    window_releases = int(window_releases)
    delta = float(delta)
    if total_rho_per_release < 0.0:
        raise ValueError("total_rho_per_release must be non-negative")
    if window_releases <= 0:
        raise ValueError("window_releases must be positive")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0,1)")
    rho = total_rho_per_release * window_releases
    if rho == 0.0:
        return 0.0
    return float(rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta)))
