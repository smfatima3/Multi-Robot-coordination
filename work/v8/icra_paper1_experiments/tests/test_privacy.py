import math

import torch

from icra_privacy.privacy import (
    epsilon_from_zcdp,
    l2_clip,
    privacy_report,
    replacement_sensitivity,
    rho_from_sigma,
    rho_from_epsilon_zcdp,
    per_release_rho_from_window_epsilon,
    sigma_from_rho,
)


def test_rho_sigma_roundtrip():
    delta = 2.0
    for rho in [0.01, 0.1, 1.0, 10.0]:
        sigma = sigma_from_rho(delta, rho)
        assert math.isclose(rho_from_sigma(delta, sigma), rho, rel_tol=1e-12)


def test_replacement_sensitivity():
    assert replacement_sensitivity(1.0) == 2.0


def test_zcdp_composition_conversion():
    report = privacy_report(
        0.05,
        {"global": 1 / 3, "zone": 1 / 3, "individual": 1 / 3},
        {"global": 1.0, "zone": 1.0, "individual": 1.0},
        1e-5,
        20,
    )
    assert math.isclose(report.total_rho_window, 1.0)
    assert math.isclose(report.epsilon_window, epsilon_from_zcdp(1.0, 1e-5))


def test_clipping_bound():
    x = torch.tensor([[3.0, 4.0], [0.1, 0.2]])
    y = l2_clip(x, 1.0)
    assert torch.all(torch.linalg.vector_norm(y, dim=-1) <= 1.000001)


def test_zcdp_inverse_conversion():
    for epsilon in [0.5, 2.0, 10.0, 50.0]:
        rho = rho_from_epsilon_zcdp(epsilon, 1e-5)
        assert math.isclose(epsilon_from_zcdp(rho, 1e-5), epsilon, rel_tol=1e-12, abs_tol=1e-12)
        per_release = per_release_rho_from_window_epsilon(epsilon, 1e-5, 20)
        assert math.isclose(per_release * 20, rho, rel_tol=1e-12, abs_tol=1e-12)
