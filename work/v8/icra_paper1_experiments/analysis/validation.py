"""Completeness checks for confirmatory artifacts, independent of training code."""
import itertools
import numpy as np


def validate_phase_b(df, phase, base):
    required = {'seed', 'method', 'epsilon_window_target', 'epsilon_window',
                'rho_per_release', 'privacy_window_releases', 'delta', 'throughput_mean', 'episodes'}
    if not required.issubset(df):
        raise ValueError(f'Missing result columns: {sorted(required.difference(df))}')
    expected = set()
    critical = float(phase['critical_epsilon_window'])
    for method in phase['methods']:
        if method == 'clean':
            expected.update((method, None, int(s)) for s in phase['critical_seeds'])
        else:
            for eps in phase['epsilon_window_values']:
                seeds = phase['critical_seeds'] if float(eps) == critical else phase['frontier_seeds']
                expected.update((method, float(eps), int(s)) for s in seeds)
    actual = []
    for row in df.itertuples():
        actual.append((row.method, None if row.method == 'clean' else float(row.epsilon_window_target), int(row.seed)))
        if not np.isfinite(row.throughput_mean) or int(row.episodes) != int(phase['evaluation_episodes']):
            raise ValueError('Nonfinite throughput or incomplete episode count')
        if row.method != 'clean':
            delta = float(base['privacy']['delta']); window = int(base['privacy']['window_releases'])
            if row.delta != delta or row.privacy_window_releases != window:
                raise ValueError('Privacy window/delta mismatch')
            rho = float(row.rho_per_release) * window
            epsilon = rho + 2 * np.sqrt(rho * np.log(1 / delta))
            if not np.isfinite(epsilon) or not np.isclose(epsilon, row.epsilon_window_target, rtol=1e-8):
                raise ValueError('Actual composed budget does not match target')
            if not np.isclose(epsilon, row.epsilon_window, rtol=1e-8):
                raise ValueError('Reported epsilon does not match accountant')
    if len(actual) != len(set(actual)):
        raise ValueError('Duplicate experimental cells')
    if set(actual) != expected:
        raise ValueError(f'Incomplete or unexpected matrix: missing={len(expected-set(actual))}, extra={len(set(actual)-expected)}')


def complete_pairs(df, column, conditions, seeds):
    expected = set(itertools.product(map(int, seeds), conditions))
    actual = [(int(r.seed), getattr(r, column)) for r in df.itertuples()]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Missing, duplicate, or unexpected paired cells')
    if not np.isfinite(df['throughput_mean']).all():
        raise ValueError('Nonfinite throughput')
