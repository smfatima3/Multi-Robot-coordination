from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the predeclared Phase B confirmatory GO/NO-GO gate.")
    parser.add_argument("--report", default="results/phase_b/confirmatory_report.json")
    parser.add_argument("--phase-config", default="configs/phase_b.yaml")
    parser.add_argument("--output-json", default="results/phase_b/decision.json")
    parser.add_argument("--output-md", default="results/phase_b/decision.md")
    parser.add_argument("--no-fail", action="store_true")
    args = parser.parse_args()

    report_path = Path(args.report)
    if not report_path.exists():
        raise FileNotFoundError(f"Missing confirmatory report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    with open(args.phase_config, encoding="utf-8") as handle:
        phase = yaml.safe_load(handle)
    gate = phase["go_no_go"]

    minimum_gain = float(gate["minimum_relative_gain_over_uniform"])
    maximum_p = float(gate["maximum_holm_p"])
    require_ci = bool(gate["require_positive_bootstrap_ci_low"])

    if report.get("matrix_complete") is not True:
        raise RuntimeError("Complete predeclared matrix validation is required")
    comparisons = report["comparisons"]
    derived = next(
        row for row in comparisons
        if row["method_a"] == "derived" and row["method_b"] == "uniform"
    )
    practical = float(derived["relative_difference"]) >= minimum_gain
    statistical = float(derived["p_value_holm"]) <= maximum_p
    ci_positive = float(derived["ci_low"]) > 0.0 if require_ci else True
    passed = bool(practical and statistical and ci_positive)

    payload = {
        "passed": passed,
        "criteria": {
            "practical_relative_gain": practical,
            "holm_adjusted_significance": statistical,
            "positive_bootstrap_difference_ci": ci_positive,
        },
        "thresholds": {
            "minimum_relative_gain_over_uniform": minimum_gain,
            "maximum_holm_p": maximum_p,
            "require_positive_bootstrap_ci_low": require_ci,
        },
        "derived_vs_uniform": derived,
        "oracle_gap_closure": report.get("oracle_gap_closure"),
        "interpretation": (
            "RQ3 is permitted only when the theorem-derived allocation beats uniform privacy by the predeclared "
            "practical threshold, survives Holm correction, and has a positive paired bootstrap interval."
        ),
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Phase B decision",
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
            f"Derived versus uniform relative difference: {float(derived['relative_difference']):.6f}",
            f"Holm adjusted p-value: {float(derived['p_value_holm']):.6g}",
            f"Paired bootstrap CI: [{float(derived['ci_low']):.6f}, {float(derived['ci_high']):.6f}]",
            f"Oracle-gap closure: {float(report.get('oracle_gap_closure', float('nan'))):.6f}",
            "",
            "Phase C must not run after a NO-GO. Revise the scientific claim instead.",
        ]
    )
    out_md = Path(args.output_md)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md)

    if not passed and not args.no_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
