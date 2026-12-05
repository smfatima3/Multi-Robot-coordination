from __future__ import annotations

import argparse

from common import allocation_slug, checkpoint_for, load_experiment_config, parse_seeds, repo_path, simplex_allocations
from icra_privacy.evaluate import evaluate_checkpoint
from icra_privacy.io import ensure_dir, write_csv, write_json
from icra_privacy.privacy import per_release_rho_from_window_epsilon, privacy_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase A2: fixed-total-budget privacy allocation surface on frozen clean policies. "
            "Every allocation at a given target epsilon has exactly the same composed zCDP cost."
        )
    )
    parser.add_argument("--checkpoint-root", default="results/phase_a/clean")
    parser.add_argument("--output-dir", default="results/phase_a/allocation_surface")
    parser.add_argument("--summary-path", default=None, help="Optional CSV summary path for sharded execution")
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    phase = load_experiment_config(["configs/phase_a.yaml"])
    acfg = phase["allocation_surface"]
    seeds = parse_seeds(args.seeds, phase["screening_seeds"])
    allocations = simplex_allocations(float(acfg["simplex_step"]), float(acfg["minimum_fraction"]))
    episodes = int(acfg["evaluation_episodes"])
    epsilon_targets = [float(x) for x in acfg["epsilon_window_values"]]
    out_dir = ensure_dir(repo_path(args.output_dir))

    base = load_experiment_config(["configs/base.yaml", "configs/method_static_hetero.yaml"], args.overrides)
    base["privacy"]["enabled"] = True
    base["evaluation"]["episodes"] = episodes
    delta = float(base["privacy"]["delta"])
    window = int(base["privacy"]["window_releases"])

    rows: list[dict] = []
    for epsilon_target in epsilon_targets:
        rho = per_release_rho_from_window_epsilon(epsilon_target, delta, window)
        eps_slug = f"eps_{epsilon_target:.3f}".replace(".", "p")
        for allocation in allocations:
            slug = allocation_slug(allocation)
            cfg = load_experiment_config(["configs/base.yaml", "configs/method_static_hetero.yaml"], args.overrides)
            cfg["privacy"]["enabled"] = True
            cfg["privacy"]["allocation_mode"] = "static"
            cfg["privacy"]["allocation_fractions"] = allocation
            cfg["privacy"]["total_rho_per_release"] = rho
            cfg["evaluation"]["episodes"] = episodes
            p = privacy_report(
                rho,
                allocation,
                cfg["model"]["message_clip_norms"],
                delta,
                window,
            )
            for seed in seeds:
                checkpoint = checkpoint_for(repo_path(args.checkpoint_root), seed)
                if not checkpoint.exists():
                    raise FileNotFoundError(f"Missing clean checkpoint: {checkpoint}")
                result = evaluate_checkpoint(
                    cfg,
                    checkpoint=checkpoint,
                    seed=200000 + seed,
                    episodes=episodes,
                    output_json=out_dir / eps_slug / slug / f"seed_{seed:03d}.json",
                )
                rows.append(
                    {
                        "seed": seed,
                        "epsilon_window_target": epsilon_target,
                        "rho_per_release_target": rho,
                        "allocation_slug": slug,
                        "alloc_global": allocation["global"],
                        "alloc_zone": allocation["zone"],
                        "alloc_individual": allocation["individual"],
                        "epsilon_window_accounted": p.epsilon_window,
                        **result,
                    }
                )

    summary_path = repo_path(args.summary_path) if args.summary_path else out_dir / "summary.csv"
    write_csv(summary_path, rows)
    if args.summary_path is None:
        write_json(out_dir / "allocations.json", allocations)
    print(summary_path)


if __name__ == "__main__":
    main()
