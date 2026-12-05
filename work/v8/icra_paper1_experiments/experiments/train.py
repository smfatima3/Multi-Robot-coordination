from __future__ import annotations

import argparse
from pathlib import Path

from common import ROOT, add_config_args, default_base_configs, load_experiment_config, repo_path
from icra_privacy.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one hierarchical RWARE policy.")
    add_config_args(parser)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    configs = args.config or default_base_configs()
    cfg = load_experiment_config(configs, args.overrides)
    checkpoint = train(cfg, seed=args.seed, run_dir=repo_path(args.run_dir))
    print(checkpoint)


if __name__ == "__main__":
    main()
