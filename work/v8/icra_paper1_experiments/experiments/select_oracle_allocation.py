from __future__ import annotations

import argparse

import pandas as pd

from common import allocation_slug, load_experiment_config, repo_path, save_generated_method
from icra_privacy.io import ensure_dir, write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select empirical static-allocation oracles from calibration-only Phase A2 data."
    )
    parser.add_argument("--summary", default="results/phase_a/allocation_surface/summary.csv")
    parser.add_argument("--phase-config", default="configs/phase_a.yaml")
    parser.add_argument("--output-dir", default="generated_configs/oracles")
    parser.add_argument("--reference-output", default="generated_configs/method_oracle.yaml")
    parser.add_argument("--audit-json", default="results/phase_a/allocation_surface/oracle_selection.json")
    args = parser.parse_args()

    phase = load_experiment_config([args.phase_config])
    reference_epsilon = float(phase["mechanism_controls"]["epsilon_window"])
    df = pd.read_csv(repo_path(args.summary))
    df = df[df.seed.isin(load_experiment_config(["configs/phase_a.yaml"])["screening_seeds"])]
    required = {
        "epsilon_window_target",
        "allocation_slug",
        "alloc_global",
        "alloc_zone",
        "alloc_individual",
        "throughput_mean",
        "seed",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    output_dir = ensure_dir(repo_path(args.output_dir))
    index: dict[str, dict] = {}
    audit: dict[str, list[dict]] = {}
    uniform_slug = allocation_slug({"global": 1 / 3, "zone": 1 / 3, "individual": 1 / 3})

    for epsilon, sub in df.groupby("epsilon_window_target"):
        grouped = (
            sub.groupby(
                ["allocation_slug", "alloc_global", "alloc_zone", "alloc_individual"],
                as_index=False,
            )
            .agg(
                mean_throughput=("throughput_mean", "mean"),
                std_seed=("throughput_mean", "std"),
                n=("seed", "nunique"),
            )
            .sort_values(["mean_throughput", "allocation_slug"], ascending=[False, True])
        )
        best = grouped.iloc[0]
        allocation = {
            "global": float(best["alloc_global"]),
            "zone": float(best["alloc_zone"]),
            "individual": float(best["alloc_individual"]),
        }
        slug = f"eps_{float(epsilon):.3f}".replace(".", "p")
        config_path = output_dir / f"oracle_{slug}.yaml"
        save_generated_method(config_path, "oracle", allocation)

        uniform_rows = grouped[grouped["allocation_slug"] == uniform_slug]
        if uniform_rows.empty:
            raise RuntimeError(f"Uniform allocation missing at epsilon={epsilon}")
        uniform_mean = float(uniform_rows.iloc[0]["mean_throughput"])
        best_mean = float(best["mean_throughput"])
        relative_headroom = (best_mean - uniform_mean) / uniform_mean if uniform_mean != 0 else float("nan")

        key = f"{float(epsilon):.12g}"
        index[key] = {
            "epsilon_window": float(epsilon),
            "config": str(config_path.relative_to(repo_path("."))),
            "allocation": allocation,
            "mean_throughput": best_mean,
            "uniform_mean_throughput": uniform_mean,
            "relative_headroom": relative_headroom,
        }
        audit[key] = grouped.to_dict(orient="records")

    epsilon_values = [float(k) for k in index]
    ref = min(epsilon_values, key=lambda value: abs(value - reference_epsilon))
    if abs(ref - reference_epsilon) > 1e-9:
        raise RuntimeError(
            f"Mechanism-control epsilon {reference_epsilon} was not evaluated in Phase A2. "
            f"Available: {epsilon_values}"
        )
    reference_allocation = index[f"{ref:.12g}"]["allocation"]
    save_generated_method(repo_path(args.reference_output), "oracle", reference_allocation)

    write_json(output_dir / "oracle_index.json", index)
    write_json(
        repo_path(args.audit_json),
        {
            "reference_epsilon_window": reference_epsilon,
            "reference_allocation": reference_allocation,
            "oracles": index,
            "rankings": audit,
        },
    )
    print(output_dir / "oracle_index.json")


if __name__ == "__main__":
    main()
