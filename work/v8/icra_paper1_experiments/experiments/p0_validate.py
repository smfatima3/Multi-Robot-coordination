from __future__ import annotations

import argparse
import importlib.util
import importlib.metadata
import math
import platform
import sys

import numpy as np
import torch

from common import add_config_args, default_base_configs, load_experiment_config, repo_path
from icra_privacy.contexts import LAYER_NAMES
from icra_privacy.io import write_json
from icra_privacy.privacy import (
    epsilon_from_zcdp,
    per_release_rho_from_window_epsilon,
    privacy_report,
    validate_fractions,
)


def package_status(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the P0 correctness, benchmark, and privacy-accounting gate.")
    add_config_args(parser)
    parser.add_argument("--output", default="results/p0/report.json")
    parser.add_argument("--require-rware", action="store_true")
    args = parser.parse_args()
    cfg = load_experiment_config(args.config or default_base_configs(), args.overrides)

    failures: list[str] = []
    warnings: list[str] = []
    pcfg = cfg["privacy"]
    mcfg = cfg["model"]

    if bool(cfg["environment"].get("normalised_coordinates", True)):
        failures.append(
            "Set environment.normalised_coordinates=false. The experiment code normalizes raw RWARE coordinates "
            "using the public grid dimensions so the representation is consistent across warehouse sizes."
        )

    try:
        fractions = validate_fractions(pcfg["allocation_fractions"])
    except Exception as exc:
        failures.append(f"invalid privacy allocation: {exc}")
        fractions = {name: 1.0 / 3.0 for name in LAYER_NAMES}

    try:
        report = privacy_report(
            total_rho_per_release=float(pcfg["total_rho_per_release"]),
            fractions=fractions,
            clip_norms=mcfg["message_clip_norms"],
            delta=float(pcfg["delta"]),
            window_releases=int(pcfg["window_releases"]),
        )
    except Exception as exc:
        failures.append(f"privacy accounting failed: {exc}")
        report = None

    weights = mcfg["alignment_weights"]
    if set(weights) != set(LAYER_NAMES):
        failures.append("alignment weights must define exactly global, zone, individual")
    elif not math.isclose(sum(float(weights[x]) for x in LAYER_NAMES), 1.0, abs_tol=1e-8):
        failures.append("alignment weights do not sum to one")

    deps = {name: package_status(name) for name in ["torch", "numpy", "yaml", "gymnasium", "rware"]}
    rware_version = None
    if deps["rware"]:
        try:
            rware_version = importlib.metadata.version("rware")
        except importlib.metadata.PackageNotFoundError:
            warnings.append("RWARE is importable but package metadata is unavailable.")
        if rware_version is not None and rware_version != "2.0.0":
            failures.append(
                f"Expected the audited RWARE version 2.0.0, found {rware_version}. "
                "Install the pinned requirements before scientific runs."
            )
    if not deps["gymnasium"] or not deps["rware"]:
        message = "Gymnasium/RWARE are not installed, so environment smoke testing cannot run."
        if args.require_rware:
            failures.append(message)
        else:
            warnings.append(message)

    env_smoke = None
    if deps["gymnasium"] and deps["rware"]:
        try:
            from icra_privacy.contexts import extract_contexts, infer_context_dimensions
            from icra_privacy.env import grid_shape, make_rware_env, n_actions, n_agents, reset_env

            env = make_rware_env(cfg, seed=0)
            obs = reset_env(env, seed=0)
            shape = grid_shape(env)
            contexts = extract_contexts(obs, progress=0.0, grid_shape=shape)
            individual_xy = contexts["individual"][..., :2]
            if not np.all((individual_xy >= -1e-7) & (individual_xy <= 1.0 + 1e-7)):
                failures.append("normalized individual position features are outside [0,1]")
            env_smoke = {
                "environment_id": cfg["environment"]["id"],
                "grid_shape": list(shape),
                "n_agents": n_agents(env),
                "n_actions": n_actions(env),
                "context_dims": infer_context_dimensions(obs, grid_shape=shape).as_dict(),
                "individual_xy_min": float(individual_xy.min()),
                "individual_xy_max": float(individual_xy.max()),
            }
            env.close()
        except Exception as exc:
            failures.append(f"RWARE smoke test failed: {exc}")

    if report is not None:
        eps_check = epsilon_from_zcdp(
            float(pcfg["total_rho_per_release"]) * int(pcfg["window_releases"]),
            float(pcfg["delta"]),
        )
        if not math.isclose(report.epsilon_window, eps_check, rel_tol=1e-12, abs_tol=1e-12):
            failures.append("privacy report epsilon does not match independent zCDP conversion check")
        inverted = per_release_rho_from_window_epsilon(
            report.epsilon_window,
            report.delta,
            report.window_releases,
        )
        if not math.isclose(inverted, report.total_rho_per_release, rel_tol=1e-10, abs_tol=1e-12):
            failures.append("epsilon-to-rho inverse does not recover the configured per-release rho")

    payload = {
        "passed": not failures,
        "failures": failures,
        "warnings": warnings,
        "dependencies": deps,
        "rware_version": rware_version,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "privacy": report.as_dict() if report is not None else None,
        "environment_smoke": env_smoke,
        "privacy_model_status": "PROVISIONAL_UNTIL_P0_PROTOCOL_IS_SIGNED_OFF",
        "privacy_subject": "one robot's clipped communicated context sequence over the declared W-release window",
        "adjacency": "replacement of that robot's entire W-release protected context sequence",
        "sensitivity_statement": "each clipped layer release has conservative replacement L2 sensitivity at most 2*C_l",
        "coordinate_policy": "RWARE emits raw integer positions; the experiment code normalizes them using public grid dimensions.",
        "rware_compatibility": "RWARE 2.0.0 built-in msg_bits is fixed at 0. Its inactive local_message observation artifact is removed before context extraction; Gymnasium passive checking is bypassed only for this upstream contract inconsistency.",
    }
    write_json(repo_path(args.output), payload)
    if failures:
        raise SystemExit("P0 FAILED: " + "; ".join(failures))
    print(f"P0 PASS with {len(warnings)} warning(s). Report: {repo_path(args.output)}")


if __name__ == "__main__":
    main()
