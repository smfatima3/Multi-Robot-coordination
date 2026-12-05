from __future__ import annotations

import argparse

from common import add_config_args, default_base_configs, load_experiment_config, repo_path
from icra_privacy.evaluate import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one trained checkpoint.")
    add_config_args(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--diagnostic-layer", default=None, choices=[None, "global", "zone", "individual"])
    parser.add_argument("--diagnostic-std", type=float, default=0.0)
    parser.add_argument("--staleness-steps", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_experiment_config(args.config or default_base_configs(), args.overrides)
    result = evaluate_checkpoint(
        cfg,
        checkpoint=repo_path(args.checkpoint),
        seed=args.seed,
        episodes=args.episodes,
        diagnostic_layer=args.diagnostic_layer,
        diagnostic_std=args.diagnostic_std,
        staleness_steps=args.staleness_steps,
        output_json=repo_path(args.output),
    )
    print(result)


if __name__ == "__main__":
    main()
