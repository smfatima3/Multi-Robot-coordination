from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import allocation_slug, load_experiment_config, repo_path, simplex_allocations
from icra_privacy.io import write_json


def paired_stats(df: pd.DataFrame, a: str, b: str) -> dict[str, float | int]:
    sub = df[df["control"].isin([a, b])][["seed", "control", "throughput_mean"]]
    pivot = sub.pivot(index="seed", columns="control", values="throughput_mean").dropna()
    if a not in pivot or b not in pivot or len(pivot) < 2:
        raise RuntimeError(f"Need paired seed results for {a} versus {b}")
    diff = pivot[a].to_numpy(dtype=float) - pivot[b].to_numpy(dtype=float)
    mean_a = float(pivot[a].mean())
    mean_b = float(pivot[b].mean())
    t, p = stats.ttest_rel(pivot[a], pivot[b])
    sd = float(diff.std(ddof=1))
    dz = float(diff.mean() / sd) if sd > 0 else float(np.copysign(np.inf, diff.mean())) if diff.mean() else 0.0
    return {
        "n": int(len(pivot)),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_difference": float(diff.mean()),
        "relative_gain": float(diff.mean() / mean_b) if mean_b != 0 else float("nan"),
        "t": float(t),
        "p": float(p),
        "cohens_dz": dz,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the predeclared Phase A go/no-go gate.")
    parser.add_argument("--phase-config", default="configs/phase_a.yaml")
    parser.add_argument("--allocation-summary", default="results/phase_a/allocation_surface/summary.csv")
    parser.add_argument("--mechanism-summary", default="results/phase_a/mechanism_controls/summary.csv")
    parser.add_argument("--derived-audit", default="results/phase_a/surrogate_validation.json")
    parser.add_argument("--output-json", default="results/phase_a/decision.json")
    parser.add_argument("--output-md", default="results/phase_a/decision.md")
    parser.add_argument("--no-fail", action="store_true")
    args = parser.parse_args()

    phase = load_experiment_config([args.phase_config])
    gate = phase["go_no_go"]
    minimum_headroom = float(gate["minimum_relative_throughput_headroom"])
    max_eps = float(gate["max_epsilon_window_for_headroom"])
    min_causal_gain = float(gate["minimum_causal_relative_gain"])
    screening_p = float(gate["screening_p_value"])
    max_oracle_gap_fraction = float(gate["maximum_uniform_oracle_gap_fraction_for_derived_target"])

    derived_audit_path = repo_path(args.derived_audit)
    if not derived_audit_path.exists():
        raise FileNotFoundError("Derived allocation audit is missing. Phase A1 did not pass its fit gate.")
    with derived_audit_path.open("r", encoding="utf-8") as handle:
        derived_audit = json.load(handle)
    fit_pass = derived_audit.get("passed") is True

    surface = pd.read_csv(repo_path(args.allocation_summary))
    surface = surface[surface.seed.isin(phase["screening_seeds"])]
    uniform_slug = allocation_slug({"global": 1 / 3, "zone": 1 / 3, "individual": 1 / 3})
    headroom_rows: list[dict] = []
    for eps, sub in surface.groupby("epsilon_window_target"):
        if float(eps) > max_eps:
            continue
        means = sub.groupby("allocation_slug")["throughput_mean"].mean()
        if uniform_slug not in means.index:
            raise RuntimeError(f"Uniform allocation missing at epsilon={eps}")
        uniform = float(means.loc[uniform_slug])
        best_slug = str(means.idxmax())
        best = float(means.loc[best_slug])
        relative = (best - uniform) / uniform if uniform != 0 else float("nan")
        headroom_rows.append(
            {
                "epsilon_window": float(eps),
                "uniform_mean": uniform,
                "best_mean": best,
                "best_allocation_slug": best_slug,
                "relative_headroom": relative,
            }
        )
    headroom_pass = any(row["relative_headroom"] >= minimum_headroom for row in headroom_rows)

    controls = pd.read_csv(repo_path(args.mechanism_summary))
    from analysis.validation import complete_pairs
    expected_controls = ["uniform_alloc_uniform_lambda", "derived_alloc_uniform_lambda", "oracle_alloc_uniform_lambda", "uniform_alloc_derived_lambda", "derived_alloc_derived_lambda", "timing_static_marginal", "timing_random_matched", "timing_contextual_public"]
    complete_pairs(controls, "control", expected_controls, phase["screening_seeds"])
    acfg = phase["allocation_surface"]
    expected_slugs = [allocation_slug(a) for a in simplex_allocations(float(acfg["simplex_step"]), float(acfg["minimum_fraction"]))]
    if set(surface["epsilon_window_target"]) != set(acfg["epsilon_window_values"]):
        raise ValueError("Incomplete allocation surface")
    for _, part in surface.groupby("epsilon_window_target"):
        complete_pairs(part, "allocation_slug", expected_slugs, phase["screening_seeds"])
    causal = paired_stats(controls, "derived_alloc_uniform_lambda", "uniform_alloc_uniform_lambda")
    oracle = paired_stats(controls, "oracle_alloc_uniform_lambda", "uniform_alloc_uniform_lambda")
    timing = paired_stats(controls, "timing_contextual_public", "timing_random_matched")
    lambda_only = paired_stats(controls, "uniform_alloc_derived_lambda", "uniform_alloc_uniform_lambda")

    causal_pass = causal["relative_gain"] >= min_causal_gain and causal["p"] <= screening_p
    oracle_gain = float(oracle["mean_difference"])
    derived_gain = float(causal["mean_difference"])
    if oracle_gain > 0:
        oracle_gap_closure = derived_gain / oracle_gain
        oracle_gap_pass = oracle_gap_closure >= (1.0 - max_oracle_gap_fraction)
    else:
        oracle_gap_closure = float("nan")
        oracle_gap_pass = False

    passed = bool(fit_pass and headroom_pass and causal_pass and oracle_gap_pass)
    payload = {
        "passed": passed,
        "criteria": {
            "local_fit": bool(fit_pass),
            "nonuniform_headroom": bool(headroom_pass),
            "privacy_allocation_causal_gain": bool(causal_pass),
            "derived_closes_oracle_gap": bool(oracle_gap_pass),
        },
        "thresholds": {
            "minimum_relative_throughput_headroom": minimum_headroom,
            "max_epsilon_window_for_headroom": max_eps,
            "minimum_causal_relative_gain": min_causal_gain,
            "screening_p_value": screening_p,
            "minimum_oracle_gap_closure": 1.0 - max_oracle_gap_fraction,
        },
        "headroom": headroom_rows,
        "causal_derived_vs_uniform": causal,
        "oracle_vs_uniform": oracle,
        "oracle_gap_closure": oracle_gap_closure,
        "lambda_only_vs_uniform": lambda_only,
        "contextual_vs_matched_random": timing,
        "interpretation": (
            "Timing is diagnostic only and is not a Phase A pass criterion. If contextual timing does not "
            "beat matched random timing, remove temporal adaptation from the paper's contribution."
        ),
    }
    write_json(repo_path(args.output_json), payload)

    lines = [
        "# Phase A decision",
        "",
        f"**Decision:** {'GO' if passed else 'NO-GO'}",
        "",
        "## Required criteria",
    ]
    for key, value in payload["criteria"].items():
        lines.append(f"- {key}: {'PASS' if value else 'FAIL'}")
    lines.extend(
        [
            "",
            "## Informational timing control",
            f"Contextual versus matched random relative gain: {timing['relative_gain']:.6f}, p={timing['p']:.6g}",
            "",
            "Phase B must not run after a NO-GO without a documented scientific redesign.",
        ]
    )
    md_path = repo_path(args.output_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(md_path)
    if not passed and not args.no_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
