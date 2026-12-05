from __future__ import annotations

import argparse
import math

import numpy as np

from common import load_experiment_config, repo_path
from icra_privacy.contexts import LAYER_NAMES
from icra_privacy.io import write_json
from icra_privacy.privacy import epsilon_from_zcdp, privacy_report, replacement_sensitivity, rho_from_sigma, sigma_from_rho
from icra_privacy.theory import allocation_objective, optimal_rho_allocation


def main() -> None:
    parser = argparse.ArgumentParser(description="Numerically audit code against the mathematical proofs.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--output", default="results/p0/theory_audit.json")
    args = parser.parse_args()

    cfg = load_experiment_config([args.base_config])
    failures: list[str] = []
    checks: dict[str, object] = {}

    clips = {layer: float(cfg["model"]["message_clip_norms"][layer]) for layer in LAYER_NAMES}
    sensitivities = {layer: replacement_sensitivity(clips[layer]) for layer in LAYER_NAMES}
    checks["sensitivities"] = sensitivities

    # Algebraic rho/sigma round trip.
    roundtrip_errors: list[float] = []
    for layer in LAYER_NAMES:
        for rho in (1e-4, 1e-2, 0.1, 1.0, 10.0):
            sigma = sigma_from_rho(sensitivities[layer], rho)
            recovered = rho_from_sigma(sensitivities[layer], sigma)
            roundtrip_errors.append(abs(recovered - rho))
    max_roundtrip = max(roundtrip_errors)
    checks["max_rho_sigma_roundtrip_error"] = max_roundtrip
    if max_roundtrip > 1e-10:
        failures.append("rho/sigma algebraic round trip exceeded tolerance")

    # Matched budget invariance under different allocations.
    total_rho = float(cfg["privacy"]["total_rho_per_release"])
    delta = float(cfg["privacy"]["delta"])
    window = int(cfg["privacy"]["window_releases"])
    allocations = [
        {"global": 1 / 3, "zone": 1 / 3, "individual": 1 / 3},
        {"global": 0.8, "zone": 0.1, "individual": 0.1},
        {"global": 0.1, "zone": 0.6, "individual": 0.3},
    ]
    eps_values = [privacy_report(total_rho, a, clips, delta, window).epsilon_window for a in allocations]
    checks["matched_budget_epsilons"] = eps_values
    if max(eps_values) - min(eps_values) > 1e-12:
        failures.append("equal total rho did not produce identical composed epsilon")
    expected_epsilon = epsilon_from_zcdp(total_rho * window, delta)
    if any(not math.isclose(value, expected_epsilon, rel_tol=1e-12, abs_tol=1e-12) for value in eps_values):
        failures.append("privacy report differs from closed form composition")

    # Numerical optimizer audit against a dense random feasible sample.
    slopes = {"global": 0.9, "zone": 2.1, "individual": 4.4}
    optimum = optimal_rho_allocation(total_rho, slopes, sensitivities)
    opt_value = allocation_objective(optimum, slopes, sensitivities)
    rng = np.random.default_rng(2027)
    worst_violation = 0.0
    for _ in range(20000):
        fractions = rng.dirichlet(np.ones(3))
        candidate = {layer: total_rho * float(fractions[idx]) for idx, layer in enumerate(LAYER_NAMES)}
        candidate_value = allocation_objective(candidate, slopes, sensitivities)
        worst_violation = max(worst_violation, opt_value - candidate_value)
    checks["optimizer_random_search_worst_violation"] = worst_violation
    checks["optimizer_test_allocation"] = optimum
    if worst_violation > 1e-9:
        failures.append("closed form allocation lost to a random feasible allocation")

    payload = {
        "passed": not failures,
        "failures": failures,
        "checks": checks,
        "proof_document": "MATHEMATICAL_PROOFS.md",
    }
    write_json(repo_path(args.output), payload)
    if failures:
        raise SystemExit("THEORY AUDIT FAILED: " + "; ".join(failures))
    print(f"Theory audit PASS. Report: {repo_path(args.output)}")


if __name__ == "__main__":
    main()
