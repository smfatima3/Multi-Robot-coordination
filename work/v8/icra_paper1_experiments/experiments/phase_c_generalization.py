from __future__ import annotations

import argparse
import copy
from pathlib import Path

from common import require_go, load_experiment_config, parse_seeds, repo_path
from icra_privacy.evaluate import evaluate_checkpoint
from icra_privacy.io import ensure_dir, write_csv
from icra_privacy.privacy import per_release_rho_from_window_epsilon


def apply_condition(cfg: dict, condition: dict) -> tuple[dict, int]:
    out = copy.deepcopy(cfg)
    staleness = int(condition.get("staleness_steps", 0))
    if "environment_id" in condition:
        out["environment"]["id"] = str(condition["environment_id"])
    if "request_queue_size" in condition:
        out["environment"]["request_queue_size"] = int(condition["request_queue_size"])
    if "sensor_range" in condition:
        out["environment"]["sensor_range"] = int(condition["sensor_range"])
    return out, staleness


def checkpoint_slug(epsilon: float) -> str:
    return f"eps_{epsilon:.3f}".replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase C: zero-shot generalization of the frozen Phase B policies and frozen "
            "privacy allocation. No retraining or per-condition retuning occurs here."
        )
    )
    parser.add_argument("--derived-config", default="generated_configs/method_derived.yaml")
    parser.add_argument("--phase-b-root", default="results/phase_b/frontier")
    parser.add_argument("--output-dir", default="results/phase_c/generalization")
    parser.add_argument("--summary-path", default=None, help="Optional CSV summary path for sharded execution")
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()
    require_go("results/phase_a/surrogate_validation.json")
    require_go("results/phase_b/decision.json")

    phase = load_experiment_config(["configs/phase_c.yaml"])
    seeds = parse_seeds(args.seeds, phase["seeds"])
    epsilon = float(phase["epsilon_window"])
    derived_path = repo_path(args.derived_config)
    if not derived_path.exists():
        raise FileNotFoundError(f"Missing derived method config: {derived_path}")

    method_configs = {
        "uniform": ["configs/method_uniform.yaml"],
        "derived": [args.derived_config],
    }
    out_dir = ensure_dir(repo_path(args.output_dir))
    phase_b_root = repo_path(args.phase_b_root)
    rows: list[dict] = []

    base_ref = load_experiment_config(["configs/base.yaml"], args.overrides)
    delta = float(base_ref["privacy"]["delta"])
    window = int(base_ref["privacy"]["window_releases"])
    rho = per_release_rho_from_window_epsilon(epsilon, delta, window)
    eps_slug = checkpoint_slug(epsilon)

    for family, conditions in phase["conditions"].items():
        for c_idx, condition in enumerate(conditions):
            condition_name = f"{family}_{c_idx:02d}"
            for method in phase["methods"]:
                base = load_experiment_config(["configs/base.yaml", *method_configs[method]], args.overrides)
                base["privacy"]["total_rho_per_release"] = rho
                base["evaluation"]["episodes"] = int(phase["evaluation_episodes"])
                cfg, staleness = apply_condition(base, condition)

                for seed in seeds:
                    checkpoint = phase_b_root / method / eps_slug / f"seed_{seed:03d}" / "checkpoint.pt"
                    if not checkpoint.exists():
                        raise FileNotFoundError(
                            f"Missing Phase B checkpoint for zero-shot Phase C: {checkpoint}. "
                            "Run Phase B at the configured Phase C epsilon first."
                        )
                    run_dir = out_dir / family / condition_name / method / f"seed_{seed:03d}"
                    result = evaluate_checkpoint(
                        cfg,
                        checkpoint=checkpoint,
                        seed=500000 + seed,
                        episodes=int(phase["evaluation_episodes"]),
                        staleness_steps=staleness,
                        output_json=run_dir / "evaluation.json",
                    )
                    rows.append(
                        {
                            "family": family,
                            "condition_index": c_idx,
                            "method": method,
                            "seed": seed,
                            "epsilon_window_target": epsilon,
                            "rho_per_release_target": rho,
                            "environment_id": cfg["environment"]["id"],
                            "request_queue_size": cfg["environment"]["request_queue_size"],
                            "staleness_steps": staleness,
                            **result,
                        }
                    )

    summary_path = repo_path(args.summary_path) if args.summary_path else out_dir / "summary.csv"
    write_csv(summary_path, rows)
    print(summary_path)


if __name__ == "__main__":
    main()
