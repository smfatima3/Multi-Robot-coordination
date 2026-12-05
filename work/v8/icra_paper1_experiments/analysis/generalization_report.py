from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from stats import paired_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description='Paired frozen-policy Phase C generalization statistics.')
    parser.add_argument('--summary', default='results/phase_c/generalization/summary.csv')
    parser.add_argument('--base-config', default='configs/base.yaml')
    parser.add_argument('--output-json', default='results/phase_c/generalization_report.json')
    parser.add_argument('--output-csv', default='results/phase_c/generalization_report.csv')
    args = parser.parse_args()

    import yaml
    with open(args.base_config, encoding='utf-8') as handle:
        base = yaml.safe_load(handle)
    iterations = int(base['statistics']['bootstrap_iterations'])
    df = pd.read_csv(args.summary)
    from validation import complete_pairs
    with open('configs/phase_c.yaml', encoding='utf-8') as handle:
        phase = yaml.safe_load(handle)
    expected_conditions = {(family, i) for family, conditions in phase['conditions'].items() for i in range(len(conditions))}
    actual_conditions = set(zip(df['family'], df['condition_index']))
    if actual_conditions != expected_conditions:
        raise ValueError('Generalization matrix is incomplete')
    rows = []
    for (family, condition_index), sub in df.groupby(['family', 'condition_index']):
        complete_pairs(sub, 'method', phase['methods'], phase['seeds'])
        pivot = sub.pivot(index='seed', columns='method', values='throughput_mean').dropna()
        if 'derived' not in pivot.columns or 'uniform' not in pivot.columns or len(pivot) < 2:
            raise ValueError('Incomplete paired generalization data')
        result = paired_comparison(
            pivot['derived'].to_numpy(),
            pivot['uniform'].to_numpy(),
            iterations=iterations,
            seed=2027 + int(condition_index),
        )
        first = sub.iloc[0]
        rows.append({
            'family': family,
            'condition_index': int(condition_index),
            'environment_id': first.get('environment_id'),
            'request_queue_size': first.get('request_queue_size'),
            'staleness_steps': first.get('staleness_steps'),
            **result.__dict__,
        })

    out_json = Path(args.output_json)
    out_csv = Path(args.output_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({'comparisons': rows}, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(out_json)


if __name__ == '__main__':
    main()
