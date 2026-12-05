from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stats import paired_comparison


def holm_adjust(p_values: list[float]) -> list[float]:
    if not np.isfinite(p_values).all() or any(p < 0 or p > 1 for p in p_values):
        raise ValueError("Holm correction requires finite p-values in [0,1]")
    m = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * float(p_values[idx]))
        running = max(running, value)
        adjusted[idx] = running
    return adjusted.tolist()


def compare(df: pd.DataFrame, method_a: str, method_b: str, epsilon: float, bootstrap_iterations: int) -> dict:
    sub = df[
        (df['method'].isin([method_a, method_b]))
        & (pd.to_numeric(df['epsilon_window_target'], errors='coerce') == float(epsilon))
    ][['seed', 'method', 'throughput_mean']]
    pivot = sub.pivot(index='seed', columns='method', values='throughput_mean')
    if pivot.isna().any().any():
        raise RuntimeError('Missing paired results; do not silently drop seeds')
    if method_a not in pivot.columns or method_b not in pivot.columns or len(pivot) < 2:
        raise RuntimeError(f'Insufficient paired data for {method_a} versus {method_b} at epsilon={epsilon}')
    result = paired_comparison(
        pivot[method_a].to_numpy(),
        pivot[method_b].to_numpy(),
        iterations=bootstrap_iterations,
        seed=2027,
    )
    return {
        'method_a': method_a,
        'method_b': method_b,
        'epsilon_window': float(epsilon),
        **result.__dict__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate predeclared Phase B paired confirmatory statistics.')
    parser.add_argument('--summary', default='results/phase_b/frontier/summary.csv')
    parser.add_argument('--phase-config', default='configs/phase_b.yaml')
    parser.add_argument('--base-config', default='configs/base.yaml')
    parser.add_argument('--output-json', default='results/phase_b/confirmatory_report.json')
    parser.add_argument('--output-csv', default='results/phase_b/confirmatory_report.csv')
    args = parser.parse_args()

    import yaml
    with open(args.phase_config, encoding='utf-8') as handle:
        phase = yaml.safe_load(handle)
    with open(args.base_config, encoding='utf-8') as handle:
        base = yaml.safe_load(handle)
    epsilon = float(phase['critical_epsilon_window'])
    iterations = int(base['statistics']['bootstrap_iterations'])
    df = pd.read_csv(args.summary)

    from validation import validate_phase_b
    validate_phase_b(df, phase, base)
    pairs = [
        ('derived', 'uniform'),
        ('oracle', 'uniform'),
        ('derived', 'oracle'),
    ]
    rows = [compare(df, a, b, epsilon, iterations) for a, b in pairs]
    adjusted = holm_adjust([float(row['p_value']) for row in rows])
    for row, p_adj in zip(rows, adjusted):
        row['p_value_holm'] = float(p_adj)

    derived_vs_uniform = rows[0]
    oracle_vs_uniform = rows[1]
    oracle_gain = float(oracle_vs_uniform['mean_difference'])
    derived_gain = float(derived_vs_uniform['mean_difference'])
    gap_closure = derived_gain / oracle_gain if oracle_gain > 0 else float('nan')

    payload = {
        'critical_epsilon_window': epsilon,
        'matrix_complete': True,
        'comparisons': rows,
        'oracle_gap_closure': gap_closure,
        'note': 'All comparisons use paired predeclared seeds. Holm adjustment covers the three primary Phase B comparisons.',
    }
    out_json = Path(args.output_json)
    out_csv = Path(args.output_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(out_json)


if __name__ == '__main__':
    main()
