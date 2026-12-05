from __future__ import annotations

import argparse
import math

from common import checkpoint_for, load_experiment_config, parse_seeds, repo_path
from icra_privacy.evaluate import evaluate_checkpoint
from icra_privacy.io import ensure_dir, write_csv
from icra_privacy.privacy import (
    epsilon_from_zcdp,
    replacement_sensitivity,
    sigma_from_rho,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase A1: frozen-policy single-layer perturbation under equal per-layer "
            "zCDP expenditure. Unperturbed layers remain clean, so this is a mechanism "
            "diagnostic rather than an end-to-end DP system comparison."
        )
    )
    parser.add_argument("--checkpoint-root", default="results/phase_a/clean")
    parser.add_argument("--output-dir", default="results/phase_a/single_layer")
    parser.add_argument("--summary-path", default=None, help="Optional CSV summary path for sharded execution")
    parser.add_argument("--seeds", default=None, help="Comma-separated seed override")
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    phase = load_experiment_config(["configs/phase_a.yaml"])
    scfg = phase["single_layer"]
    seeds = parse_seeds(args.seeds, phase["screening_seeds"])
    layers = list(scfg["layers"])
    rhos = [float(x) for x in scfg["diagnostic_rho_per_release_values"]]
    episodes = int(scfg["evaluation_episodes"])
    out_dir = ensure_dir(repo_path(args.output_dir))

    cfg = load_experiment_config(["configs/base.yaml", "configs/method_clean.yaml"], args.overrides)
    cfg["evaluation"]["episodes"] = episodes
    cfg["privacy"]["enabled"] = False
    delta = float(cfg["privacy"]["delta"])
    window = int(cfg["privacy"]["window_releases"])

    rows: list[dict] = []
    for seed in seeds:
        checkpoint = checkpoint_for(repo_path(args.checkpoint_root), seed)
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing clean checkpoint: {checkpoint}. Train it first.")

        eval_seed = 100000 + seed
        clean_output = out_dir / f"seed_{seed:03d}_clean.json"
        clean = evaluate_checkpoint(
            cfg,
            checkpoint=checkpoint,
            seed=eval_seed,
            episodes=episodes,
            diagnostic_layer=None,
            diagnostic_std=0.0,
            output_json=clean_output,
        )
        rows.append(
            {
                "seed": seed,
                "layer": "clean",
                "diagnostic_rho_per_release": math.inf,
                "diagnostic_sigma": 0.0,
                "diagnostic_epsilon_window_if_repeated_alone": math.inf,
                **clean,
            }
        )

        for layer in layers:
            sensitivity = replacement_sensitivity(float(cfg["model"]["message_clip_norms"][layer]))
            for rho in rhos:
                sigma = sigma_from_rho(sensitivity, rho)
                epsilon_window = epsilon_from_zcdp(rho * window, delta)
                output = out_dir / f"seed_{seed:03d}_{layer}_rho_{rho:.6f}.json"
                result = evaluate_checkpoint(
                    cfg,
                    checkpoint=checkpoint,
                    seed=eval_seed,
                    episodes=episodes,
                    diagnostic_layer=layer,
                    diagnostic_std=sigma,
                    output_json=output,
                )
                rows.append(
                    {
                        "seed": seed,
                        "layer": layer,
                        "diagnostic_rho_per_release": rho,
                        "diagnostic_sigma": sigma,
                        "diagnostic_epsilon_window_if_repeated_alone": epsilon_window,
                        **result,
                    }
                )

    summary_path = repo_path(args.summary_path) if args.summary_path else out_dir / "summary.csv"
    write_csv(summary_path, rows)
    print(summary_path)


if __name__ == "__main__":
    main()
