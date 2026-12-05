from __future__ import annotations

import argparse
import copy

from common import completed_checkpoint, load_experiment_config, parse_seeds, repo_path
from icra_privacy.evaluate import evaluate_checkpoint
from icra_privacy.io import ensure_dir, write_csv
from icra_privacy.privacy import per_release_rho_from_window_epsilon
from icra_privacy.trainer import train

LAYERS = ("global", "zone", "individual")


def _uniform() -> dict[str, float]:
    return {name: 1.0 / 3.0 for name in LAYERS}


def _cfg_static(base: dict, name: str, allocation: dict, weights: dict, rho: float, train_steps: int, eval_eps: int) -> dict:
    cfg = copy.deepcopy(base)
    cfg["method"] = {"name": name}
    cfg["privacy"]["enabled"] = True
    cfg["privacy"]["total_rho_per_release"] = rho
    cfg["privacy"]["allocation_mode"] = "static"
    cfg["privacy"]["allocation_fractions"] = {k: float(allocation[k]) for k in LAYERS}
    cfg["model"]["alignment_weights"] = {k: float(weights[k]) for k in LAYERS}
    cfg["training"]["total_environment_steps"] = train_steps
    cfg["evaluation"]["episodes"] = eval_eps
    return cfg


def _cfg_random(base: dict, name: str, calibration: dict, weights: dict, rho: float, train_steps: int, eval_eps: int) -> dict:
    cfg = copy.deepcopy(base)
    cfg["method"] = {"name": name}
    cfg["privacy"]["enabled"] = True
    cfg["privacy"]["total_rho_per_release"] = rho
    cfg["privacy"]["allocation_mode"] = "random"
    cfg["privacy"]["random_allocations"] = calibration["random_allocations"]
    cfg["privacy"]["random_probabilities"] = calibration["random_probabilities"]
    cfg["model"]["alignment_weights"] = {k: float(weights[k]) for k in LAYERS}
    cfg["training"]["total_environment_steps"] = train_steps
    cfg["evaluation"]["episodes"] = eval_eps
    return cfg


def _cfg_contextual(base: dict, name: str, weights: dict, rho: float, train_steps: int, eval_eps: int) -> dict:
    cfg = copy.deepcopy(base)
    cfg["method"] = {"name": name}
    cfg["privacy"]["enabled"] = True
    cfg["privacy"]["total_rho_per_release"] = rho
    cfg["privacy"]["allocation_mode"] = "contextual_public"
    cfg["model"]["alignment_weights"] = {k: float(weights[k]) for k in LAYERS}
    cfg["training"]["total_environment_steps"] = train_steps
    cfg["evaluation"]["episodes"] = eval_eps
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase A3: causal privacy-allocation, alignment-weight, and timing controls."
    )
    parser.add_argument("--derived-config", default="generated_configs/method_derived.yaml")
    parser.add_argument("--schedule-calibration", default="generated_configs/schedule_calibration.yaml")
    parser.add_argument("--oracle-config", default="generated_configs/method_oracle.yaml")
    parser.add_argument("--output-dir", default="results/phase_a/mechanism_controls")
    parser.add_argument("--summary-path", default=None, help="Optional CSV summary path for sharded execution")
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    phase = load_experiment_config(["configs/phase_a.yaml"])
    base = load_experiment_config(["configs/base.yaml"], args.overrides)
    pcfg = phase["mechanism_controls"]
    seeds = parse_seeds(args.seeds, phase["screening_seeds"])
    train_steps = int(pcfg["train_environment_steps"])
    eval_eps = int(pcfg["evaluation_episodes"])
    epsilon = float(pcfg["epsilon_window"])
    delta = float(base["privacy"]["delta"])
    window = int(base["privacy"]["window_releases"])
    rho = per_release_rho_from_window_epsilon(epsilon, delta, window)

    derived_doc = load_experiment_config([args.derived_config])
    derived = {k: float(derived_doc["privacy"]["allocation_fractions"][k]) for k in LAYERS}
    oracle_doc = load_experiment_config([args.oracle_config])
    oracle = {k: float(oracle_doc["privacy"]["allocation_fractions"][k]) for k in LAYERS}
    uniform = _uniform()

    schedule_doc = load_experiment_config([args.schedule_calibration])
    calibration = schedule_doc["privacy"]
    marginal = {k: float(calibration["matched_static_marginal"][k]) for k in LAYERS}

    controls = {
        "uniform_alloc_uniform_lambda": _cfg_static(base, "uniform_alloc_uniform_lambda", uniform, uniform, rho, train_steps, eval_eps),
        "derived_alloc_uniform_lambda": _cfg_static(base, "derived_alloc_uniform_lambda", derived, uniform, rho, train_steps, eval_eps),
        "oracle_alloc_uniform_lambda": _cfg_static(base, "oracle_alloc_uniform_lambda", oracle, uniform, rho, train_steps, eval_eps),
        "uniform_alloc_derived_lambda": _cfg_static(base, "uniform_alloc_derived_lambda", uniform, derived, rho, train_steps, eval_eps),
        "derived_alloc_derived_lambda": _cfg_static(base, "derived_alloc_derived_lambda", derived, derived, rho, train_steps, eval_eps),
        "timing_static_marginal": _cfg_static(base, "timing_static_marginal", marginal, uniform, rho, train_steps, eval_eps),
        "timing_random_matched": _cfg_random(base, "timing_random_matched", calibration, uniform, rho, train_steps, eval_eps),
        "timing_contextual_public": _cfg_contextual(base, "timing_contextual_public", uniform, rho, train_steps, eval_eps),
    }

    out_dir = ensure_dir(repo_path(args.output_dir))
    rows: list[dict] = []
    for name, cfg in controls.items():
        for seed in seeds:
            run_dir = out_dir / name / f"seed_{seed:03d}"
            checkpoint = run_dir / "checkpoint.pt"
            if not completed_checkpoint(checkpoint, cfg):
                checkpoint = train(cfg, seed=seed, run_dir=run_dir)
            result = evaluate_checkpoint(
                cfg,
                checkpoint=checkpoint,
                seed=300000 + seed,
                episodes=eval_eps,
                output_json=run_dir / "evaluation.json",
            )
            rows.append(
                {
                    "control": name,
                    "seed": seed,
                    "epsilon_window_target": epsilon,
                    "rho_per_release_target": rho,
                    **result,
                }
            )

    summary_path = repo_path(args.summary_path) if args.summary_path else out_dir / "summary.csv"
    write_csv(summary_path, rows)
    print(summary_path)


if __name__ == "__main__":
    main()
