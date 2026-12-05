"""Regression cases for audited numerical and statistical failures."""
import importlib.util
from pathlib import Path
import math
import pytest
import torch
from icra_privacy.privacy import layer_sigmas_tensor, rho_from_epsilon_zcdp, epsilon_from_zcdp


def test_small_epsilon_inverse_is_stable():
    epsilon = 1e-14
    rho = rho_from_epsilon_zcdp(epsilon, 1e-5)
    assert rho > 0
    assert math.isclose(epsilon_from_zcdp(rho, 1e-5), epsilon, rel_tol=1e-12)


def test_requested_small_rho_is_not_silently_increased():
    fractions = torch.full((1, 3), 1 / 3, dtype=torch.float64)
    out = layer_sigmas_tensor(1e-15, fractions, {k:1 for k in ('global','zone','individual')})
    assert out['global'].item() == pytest.approx(2 / math.sqrt(2e-15 / 3))


def test_invalid_tensor_allocation_fails():
    with pytest.raises(ValueError):
        layer_sigmas_tensor(1, torch.tensor([[.5,.5,.5]]), {k:1 for k in ('global','zone','individual')})


def test_evaluation_identity_does_not_overwrite_training_seed():
    from icra_privacy import evaluate
    source = Path(evaluate.__file__).read_text()
    assert '"evaluation_seed": int(seed)' in source
