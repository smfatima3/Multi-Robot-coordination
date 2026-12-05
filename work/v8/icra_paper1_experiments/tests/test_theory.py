import math

import numpy as np
import torch

from icra_privacy.contexts import LAYER_NAMES
from icra_privacy.privacy import l2_clip, privacy_report, replacement_sensitivity
from icra_privacy.theory import (
    allocation_objective,
    matched_budget_epsilon,
    optimal_allocation_fractions,
    optimal_rho_allocation,
)


def test_clipped_replacement_sensitivity_bound_is_respected_numerically():
    rng = np.random.default_rng(7)
    radius = 1.7
    for _ in range(500):
        x = torch.as_tensor(rng.normal(size=(1, 13)), dtype=torch.float64)
        y = torch.as_tensor(rng.normal(size=(1, 13)), dtype=torch.float64)
        cx = l2_clip(x, radius)
        cy = l2_clip(y, radius)
        distance = float(torch.linalg.vector_norm(cx - cy, dim=-1).item())
        assert distance <= replacement_sensitivity(radius) + 1e-10


def test_equal_total_rho_implies_equal_composed_epsilon_for_all_allocations():
    total_rho = 0.037
    delta = 1e-6
    window = 17
    clips = {name: 1.0 for name in LAYER_NAMES}
    allocations = [
        {"global": 1 / 3, "zone": 1 / 3, "individual": 1 / 3},
        {"global": 0.8, "zone": 0.1, "individual": 0.1},
        {"global": 0.05, "zone": 0.35, "individual": 0.60},
    ]
    expected = matched_budget_epsilon(total_rho, window, delta)
    for allocation in allocations:
        report = privacy_report(total_rho, allocation, clips, delta, window)
        assert math.isclose(report.epsilon_window, expected, rel_tol=1e-12, abs_tol=1e-12)


def test_theorem_allocation_beats_uniform_and_random_feasible_allocations():
    slopes = {"global": 0.7, "zone": 2.3, "individual": 5.1}
    sensitivities = {"global": 1.2, "zone": 2.0, "individual": 0.8}
    total_rho = 0.4
    optimum = optimal_rho_allocation(total_rho, slopes, sensitivities)
    opt_value = allocation_objective(optimum, slopes, sensitivities)

    uniform = {name: total_rho / 3.0 for name in LAYER_NAMES}
    assert opt_value <= allocation_objective(uniform, slopes, sensitivities) + 1e-12

    rng = np.random.default_rng(11)
    for _ in range(10000):
        fractions = rng.dirichlet(np.ones(3))
        candidate = {name: total_rho * float(fractions[idx]) for idx, name in enumerate(LAYER_NAMES)}
        assert opt_value <= allocation_objective(candidate, slopes, sensitivities) + 1e-10


def test_optimal_fractions_are_positive_and_sum_to_one():
    slopes = {"global": 1.0, "zone": 4.0, "individual": 9.0}
    sensitivities = {name: 2.0 for name in LAYER_NAMES}
    fractions = optimal_allocation_fractions(slopes, sensitivities)
    assert all(value > 0.0 for value in fractions.values())
    assert math.isclose(sum(fractions.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    # With equal sensitivities, scores are proportional to sqrt(s) = 1:2:3.
    np.testing.assert_allclose(
        [fractions[name] for name in LAYER_NAMES],
        np.asarray([1 / 6, 2 / 6, 3 / 6]),
        rtol=1e-12,
        atol=1e-12,
    )
