from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedComparison:
    n: int
    mean_a: float
    mean_b: float
    mean_difference: float
    relative_difference: float
    ci_low: float
    ci_high: float
    t_statistic: float
    p_value: float
    dz: float


def percentile_bootstrap_mean(values: np.ndarray, confidence: float = 0.95, iterations: int = 10000, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty vector")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, values.size), replace=True).mean(axis=1)
    alpha = 1.0 - confidence
    return float(np.quantile(samples, alpha / 2.0)), float(np.quantile(samples, 1.0 - alpha / 2.0))


def paired_comparison(a: Iterable[float], b: Iterable[float], confidence: float = 0.95, iterations: int = 10000, seed: int = 0) -> PairedComparison:
    a = np.asarray(list(a), dtype=np.float64)
    b = np.asarray(list(b), dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("paired vectors must have the same one-dimensional shape and n>=2")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("paired data must be finite")
    diff = a - b
    ci_low, ci_high = percentile_bootstrap_mean(diff, confidence, iterations, seed)
    if np.all(diff == diff[0]):
        t_stat, p_value = (0.0, 1.0) if diff[0] == 0 else (float(np.copysign(np.inf, diff[0])), 0.0)
    else:
        t_stat, p_value = stats.ttest_rel(a, b)
    sd = float(diff.std(ddof=1))
    dz = float(diff.mean() / sd) if sd > 0 else float(np.copysign(np.inf, diff.mean())) if diff.mean() != 0 else 0.0
    return PairedComparison(
        n=int(a.size),
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        mean_difference=float(diff.mean()),
        relative_difference=float(diff.mean() / b.mean()) if b.mean() != 0 else float("nan"),
        ci_low=ci_low,
        ci_high=ci_high,
        t_statistic=float(t_stat),
        p_value=float(p_value),
        dz=dz,
    )
