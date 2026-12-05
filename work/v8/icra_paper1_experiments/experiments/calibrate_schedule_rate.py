from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import load_experiment_config, repo_path
from icra_privacy.io import write_yaml, write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate the marginal late-schedule rate from clean Phase A1 episode lengths. "
            "This makes the random timing control match the contextual schedule's observed marginal rate."
        )
    )
    parser.add_argument("--single-layer-dir", default="results/phase_a/single_layer")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--output-yaml", default="generated_configs/schedule_calibration.yaml")
    parser.add_argument("--audit-json", default="results/phase_a/schedule_calibration.json")
    args = parser.parse_args()

    cfg = load_experiment_config([args.base_config])
    threshold = float(cfg["privacy"]["contextual_public_progress_threshold"])
    max_steps = int(cfg["environment"]["max_steps"])
    threshold_step = int(math.ceil(threshold * max_steps))
    root = repo_path(args.single_layer_dir)
    files = sorted(root.glob("seed_*_clean.json"))
    if not files:
        raise FileNotFoundError(f"No clean Phase A1 evaluations found in {root}")

    total_steps = 0
    late_steps = 0
    episode_count = 0
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        for episode in payload["episodes"]:
            length = int(round(float(episode["length"])))
            total_steps += length
            late_steps += max(length - threshold_step, 0)
            episode_count += 1

    if total_steps <= 0:
        raise RuntimeError("No evaluation steps available for schedule calibration")
    p_late = late_steps / float(total_steps)
    p_early = 1.0 - p_late

    early = {k: float(v) for k, v in cfg["privacy"]["contextual_early"].items()}
    late = {k: float(v) for k, v in cfg["privacy"]["contextual_late"].items()}
    marginal = {k: p_early * early[k] + p_late * late[k] for k in early}
    norm = sum(marginal.values())
    marginal = {k: v / norm for k, v in marginal.items()}

    out = {
        "privacy": {
            "random_allocations": [early, late],
            "random_probabilities": [p_early, p_late],
            "matched_static_marginal": marginal,
        },
        "calibration": {
            "contextual_threshold": threshold,
            "threshold_step": threshold_step,
            "episode_count": episode_count,
            "total_steps": total_steps,
            "late_steps": late_steps,
            "late_probability": p_late,
        },
    }
    write_yaml(repo_path(args.output_yaml), out)
    write_json(repo_path(args.audit_json), out)
    print(repo_path(args.output_yaml))


if __name__ == "__main__":
    main()
