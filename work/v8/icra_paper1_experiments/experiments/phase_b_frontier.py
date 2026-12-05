from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import require_go, completed_checkpoint, load_experiment_config, parse_seeds, repo_path
from icra_privacy.evaluate import evaluate_checkpoint
from icra_privacy.io import ensure_dir, write_csv
from icra_privacy.privacy import per_release_rho_from_window_epsilon
from icra_privacy.trainer import train


def _load_oracle_index(path: Path) -> dict[str, dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _oracle_config_for(index: dict[str, dict], epsilon: float) -> str:
    candidates = [(abs(float(key) - epsilon), row["config"]) for key, row in index.items()]
    if not candidates:
        raise ValueError("Oracle index is empty")
    distance, config = min(candidates, key=lambda x: x[0])
    if distance > 1e-9:
        raise KeyError(f"No calibration oracle for epsilon_window={epsilon}")
    return str(config)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase B: confirmatory matched-composed-budget privacy-utility frontier."
    )
    parser.add_argument("--derived-config", default="generated_configs/method_derived.yaml")
    parser.add_argument("--oracle-index", default="generated_configs/oracles/oracle_index.json")
    parser.add_argument("--output-dir", default="results/phase_b/frontier")
    parser.add_argument("--summary-path", default=None, help="Optional CSV summary path for sharded execution")
    parser.add_argument("--seeds", default=None, help="Override all seed sets with a comma-separated list")
    parser.add_argument("--seed", type=int, default=None, help="Run one predeclared seed while preserving frontier/critical membership")
    parser.add_argument("--methods", default=None, help="Comma-separated subset")
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()
    require_go("results/phase_a/surrogate_validation.json")
    require_go("results/phase_a/decision.json")

    phase = load_experiment_config(["configs/phase_b.yaml"])
    if args.seed is not None and args.seeds is not None:
        raise ValueError("Use either --seed or --seeds, not both")
    if args.seed is not None:
        seed = int(args.seed)
        frontier_declared = {int(x) for x in phase["frontier_seeds"]}
        critical_declared = {int(x) for x in phase["critical_seeds"]}
        if seed not in frontier_declared and seed not in critical_declared:
            raise ValueError(f"Seed {seed} is not in the predeclared Phase B seed sets")
        frontier_seeds = [seed] if seed in frontier_declared else []
        critical_seeds = [seed] if seed in critical_declared else []
    else:
        frontier_seeds = parse_seeds(args.seeds, phase["frontier_seeds"])
        critical_seeds = parse_seeds(args.seeds, phase["critical_seeds"])
    epsilon_values = [float(x) for x in phase["epsilon_window_values"]]
    critical_epsilon = float(phase["critical_epsilon_window"])
    methods = list(phase["methods"])
    if args.methods:
        methods = [x.strip() for x in args.methods.split(",") if x.strip()]

    allowed = {"uniform", "derived", "oracle", "clean"}
    unknown = set(methods).difference(allowed)
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")

    derived_path = repo_path(args.derived_config)
    if "derived" in methods and not derived_path.exists():
        raise FileNotFoundError(f"Missing derived config: {derived_path}")
    oracle_path = repo_path(args.oracle_index)
    oracle_index = _load_oracle_index(oracle_path) if "oracle" in methods else {}

    out_dir = ensure_dir(repo_path(args.output_dir))
    rows: list[dict] = []

    base_for_privacy = load_experiment_config(["configs/base.yaml"], args.overrides)
    delta = float(base_for_privacy["privacy"]["delta"])
    window = int(base_for_privacy["privacy"]["window_releases"])

    for method in methods:
        if method == "clean":
            cfg = load_experiment_config(["configs/base.yaml", "configs/method_clean.yaml"], args.overrides)
            cfg["training"]["total_environment_steps"] = int(phase["training_environment_steps"])
            cfg["evaluation"]["episodes"] = int(phase["evaluation_episodes"])
            for seed in critical_seeds:
                run_dir = out_dir / method / "clean" / f"seed_{seed:03d}"
                checkpoint = run_dir / "checkpoint.pt"
                if not completed_checkpoint(checkpoint, cfg):
                    checkpoint = train(cfg, seed=seed, run_dir=run_dir)
                result = evaluate_checkpoint(
                    cfg,
                    checkpoint=checkpoint,
                    seed=400000 + seed,
                    episodes=int(phase["evaluation_episodes"]),
                    output_json=run_dir / "evaluation.json",
                )
                rows.append(
                    {
                        "method": method,
                        "epsilon_window_target": None,
                        "rho_per_release_target": None,
                        "seed": seed,
                        **result,
                    }
                )
            continue

        for epsilon in epsilon_values:
            rho = per_release_rho_from_window_epsilon(epsilon, delta, window)
            seeds = critical_seeds if abs(epsilon - critical_epsilon) <= 1e-9 else frontier_seeds

            if method == "uniform":
                method_cfg = "configs/method_uniform.yaml"
            elif method == "derived":
                method_cfg = _oracle_config_for(_load_oracle_index(repo_path("generated_configs/derived_index.json")), epsilon)
            else:
                method_cfg = _oracle_config_for(oracle_index, epsilon)

            cfg = load_experiment_config(["configs/base.yaml", method_cfg], args.overrides)
            cfg["training"]["total_environment_steps"] = int(phase["training_environment_steps"])
            cfg["evaluation"]["episodes"] = int(phase["evaluation_episodes"])
            cfg["privacy"]["total_rho_per_release"] = rho
            slug = f"eps_{epsilon:.3f}".replace(".", "p")

            for seed in seeds:
                run_dir = out_dir / method / slug / f"seed_{seed:03d}"
                checkpoint = run_dir / "checkpoint.pt"
                if not completed_checkpoint(checkpoint, cfg):
                    checkpoint = train(cfg, seed=seed, run_dir=run_dir)
                result = evaluate_checkpoint(
                    cfg,
                    checkpoint=checkpoint,
                    seed=400000 + seed,
                    episodes=int(phase["evaluation_episodes"]),
                    output_json=run_dir / "evaluation.json",
                )
                rows.append(
                    {
                        "method": method,
                        "epsilon_window_target": epsilon,
                        "rho_per_release_target": rho,
                        "seed": seed,
                        **result,
                    }
                )

    summary_path = repo_path(args.summary_path) if args.summary_path else out_dir / "summary.csv"
    write_csv(summary_path, rows)
    print(summary_path)


if __name__ == "__main__":
    main()
