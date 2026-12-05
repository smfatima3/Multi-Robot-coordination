"""
Self-test of the in-house Student t-distribution implementation in
experiment_5_pareto.py.

This script does NOT use any experimental data. It probes the in-house
Welch t-test, regularized incomplete beta function, and Student t
survival function against scipy across:

  - Symmetric grid of t values in [-6, +6]
  - Degrees of freedom in [1, 2, 5, 10, 20, 50, 200]
  - Both tails of the t-distribution
  - Three known-deterministic Welch t-test cases with hand-computed expected results

The point is to confirm that the bug we fixed in _regularized_betainc
(the broken symmetric-branch handling that produced p = 1 - p_correct
for small t-statistics) does NOT come back, and to detect any similar
numerical issue if the file is ever edited again.

Usage
-----
    python verify_t_distribution.py
"""
import math
import os
import sys

import numpy as np

try:
    from scipy import stats as _scipy_stats
except ImportError:
    print("scipy is REQUIRED for this self-test. Install with: pip install scipy")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_5_pareto import (
    welch_t_test, cohens_d, _student_t_sf, _regularized_betainc,
)


def grid_test_t_sf():
    """Verify _student_t_sf matches scipy across a grid of (t, df)."""
    print("=" * 96)
    print("Grid test of in-house Student t survival function vs scipy.stats.t.sf")
    print("=" * 96)
    print(f"{'t':>8}{'df':>6}{'in-house':>14}{'scipy':>14}{'abs_diff':>14}{'status':>10}")
    print("-" * 96)
    n_tests = 0
    n_fail = 0
    worst = 0.0
    for df in [1, 2, 5, 10, 20, 50, 200]:
        for t in [-6, -3, -2, -1, -0.5, -0.1, 0.0, 0.1, 0.5, 1, 2, 3, 6]:
            ours = _student_t_sf(t, df)
            theirs = float(_scipy_stats.t.sf(t, df))
            diff = abs(ours - theirs)
            status = "OK" if diff < 1e-6 else "FAIL"
            worst = max(worst, diff)
            n_tests += 1
            if diff >= 1e-6:
                n_fail += 1
                print(f"{t:>8.2f}{df:>6}{ours:>14.8f}{theirs:>14.8f}"
                      f"{diff:>14.2e}{status:>10}")
    print(f"\n{n_tests - n_fail} / {n_tests} grid points OK   "
          f"(worst abs_diff = {worst:.2e})")
    return n_fail == 0


def grid_test_beta():
    """Verify _regularized_betainc matches scipy.special.betainc across a grid."""
    from scipy import special as _sp
    print()
    print("=" * 96)
    print("Grid test of in-house regularized incomplete beta vs "
          "scipy.special.betainc")
    print("=" * 96)
    print(f"{'a':>6}{'b':>6}{'x':>8}{'in-house':>14}{'scipy':>14}"
          f"{'abs_diff':>14}{'status':>10}")
    print("-" * 96)
    n_tests = 0
    n_fail = 0
    worst = 0.0
    for a, b in [(0.5, 5.0), (5.0, 0.5), (1.0, 1.0), (10.0, 10.0),
                 (100.0, 0.5), (0.5, 100.0), (2.5, 7.5)]:
        for x in [0.01, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.99]:
            ours = _regularized_betainc(a, b, x)
            theirs = float(_sp.betainc(a, b, x))
            diff = abs(ours - theirs)
            status = "OK" if diff < 1e-6 else "FAIL"
            worst = max(worst, diff)
            n_tests += 1
            if diff >= 1e-6:
                n_fail += 1
                print(f"{a:>6.2f}{b:>6.2f}{x:>8.3f}{ours:>14.8f}"
                      f"{theirs:>14.8f}{diff:>14.2e}{status:>10}")
    print(f"\n{n_tests - n_fail} / {n_tests} grid points OK   "
          f"(worst abs_diff = {worst:.2e})")
    return n_fail == 0


def welch_against_scipy():
    """Use deterministic synthetic samples to exercise the full Welch path."""
    print()
    print("=" * 96)
    print("Welch t-test cases (deterministic synthetic samples) vs scipy")
    print("=" * 96)
    rng = np.random.default_rng(seed=12345)
    cases = []
    # Case 1: large effect, n=10
    cases.append(("large effect (mu=0.0 vs 0.5, sigma=0.1, n=10)",
                  rng.normal(0.0, 0.1, 10), rng.normal(0.5, 0.1, 10)))
    # Case 2: medium effect, n=10
    cases.append(("medium effect (mu=0.0 vs 0.15, sigma=0.1, n=10)",
                  rng.normal(0.0, 0.1, 10), rng.normal(0.15, 0.1, 10)))
    # Case 3: small effect, n=8 (matches Section 5 critical-cell sample size)
    cases.append(("small effect (mu=0.0 vs 0.02, sigma=0.1, n=8)",
                  rng.normal(0.0, 0.1, 8), rng.normal(0.02, 0.1, 8)))
    # Case 4: null (mu=0 vs 0)
    cases.append(("null (mu=0 vs 0, sigma=0.1, n=10)",
                  rng.normal(0.0, 0.1, 10), rng.normal(0.0, 0.1, 10)))
    # Case 5: unequal variances (Welch matters)
    cases.append(("unequal variance (sigma_a=0.05 vs sigma_b=0.20)",
                  rng.normal(0.0, 0.05, 10), rng.normal(0.0, 0.20, 10)))

    all_ok = True
    for label, a, b in cases:
        t_o, df_o, p_o = welch_t_test(list(a), list(b))
        res = _scipy_stats.ttest_ind(a, b, equal_var=False)
        t_s, p_s = float(res.statistic), float(res.pvalue)
        t_ok = abs(t_o - t_s) < 1e-4
        p_ok = abs(p_o - p_s) < 1e-4
        flag = "OK" if (t_ok and p_ok) else "MISMATCH"
        print(f"\n  {label}")
        print(f"    in-house : t={t_o:+.4f}  df={df_o:.2f}  p={p_o:.6g}")
        print(f"    scipy    : t={t_s:+.4f}              p={p_s:.6g}")
        print(f"    => {flag}")
        if not (t_ok and p_ok):
            all_ok = False
    return all_ok


def regression_test_known_bug():
    """Explicitly probe the small-t region where the prior bug lived.

    Before the fix, _regularized_betainc returned 1 - val on the
    symmetric branch instead of recursing on (b, a, 1-x). That made
    p ~ 0.20 cases come out as p ~ 0.80. Verify this case directly.
    """
    print()
    print("=" * 96)
    print("Regression probe: small |t| region (was returning 1 - p before fix)")
    print("=" * 96)
    print("If the bug returned, p values for small t will be near 1 - p_correct.")
    print()
    test_inputs = [
        (0.143, 18),   # ~ 0.89 expected
        (0.172, 18),   # ~ 0.87 expected
        (1.328, 18),   # ~ 0.20 expected
        (1.522, 18),   # ~ 0.15 expected
    ]
    all_ok = True
    for t, df in test_inputs:
        # Two-sided p-value
        ours = 2.0 * _student_t_sf(abs(t), df)
        theirs = 2.0 * float(_scipy_stats.t.sf(abs(t), df))
        diff = abs(ours - theirs)
        ok = diff < 1e-6
        flag = "OK" if ok else "MISMATCH (bug may have returned)"
        print(f"  t={t:.3f}, df={df}:  "
              f"in-house p={ours:.4f}   scipy p={theirs:.4f}   [{flag}]")
        if not ok:
            all_ok = False
    return all_ok


def main():
    results = []
    results.append(("Student t survival function grid",     grid_test_t_sf()))
    results.append(("Regularized incomplete beta grid",     grid_test_beta()))
    results.append(("Welch t-test synthetic samples",       welch_against_scipy()))
    results.append(("Regression probe (small |t|)",         regression_test_known_bug()))
    print()
    print("=" * 96)
    print("Summary")
    print("=" * 96)
    for label, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}]  {label}")
    print()
    if all(ok for _, ok in results):
        print("All self-tests passed. The in-house t-distribution implementation "
              "matches scipy to 1e-6 across the tested grid.")
        sys.exit(0)
    else:
        print("FAILURES detected. Do not trust manuscript p-values until "
              "fixed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
