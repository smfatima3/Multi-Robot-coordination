"""
Verify the Section 5 and 6 statistics in paper1.tex against scipy.

This script:
  1. Reads per-seed all-tasks-done rates from the metrics.npz files written
     by experiment_2_fixed_dp.py, experiment_3_adaptive_dp.py, and
     experiment_4_independent_local_dp.py.
  2. Computes means, standard deviations, and the four key pairwise Welch
     t-tests using BOTH the in-house functions from experiment_5_pareto.py
     AND scipy.stats.ttest_ind(equal_var=False).
  3. Prints both columns side by side so any discrepancy is visible.

No hardcoded experimental values. Every number comes from disk.

Usage
-----
    python verify_section_5_6.py
    python verify_section_5_6.py --root ./results
    python verify_section_5_6.py --root ./results --critical_seeds 0,2,4,6,8,10,12,14
"""
import argparse
import os
import sys

import numpy as np

try:
    from scipy import stats as _scipy_stats
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False
    print("WARNING: scipy not installed. Will only run the in-house implementation.")
    print("         Install scipy for cross-validation: pip install scipy")
    print()

# Import the audited in-house statistical functions.
# This script must live in the same directory as experiment_5_pareto.py.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_5_pareto import welch_t_test, cohens_d


FINAL_FRACTION = 0.10   # last 10% of training updates, as used by Exp 5


def load_final_window(npz_path: str, metric: str = "all_tasks_done_rate"):
    """Read a single run's metrics.npz and return the mean of the final-window."""
    if not os.path.exists(npz_path):
        return None
    data = np.load(npz_path, allow_pickle=True)
    if metric not in data.files:
        return None
    arr = data[metric]
    n_final = max(1, int(len(arr) * FINAL_FRACTION))
    return float(arr[-n_final:].mean())


def load_cell(root: str, subdirs: list, metric: str = "all_tasks_done_rate"):
    """Load all per-seed final-window means for one cell."""
    values = []
    missing = []
    for sd in subdirs:
        v = load_final_window(os.path.join(root, sd, "metrics.npz"), metric)
        if v is None:
            missing.append(sd)
        else:
            values.append(v)
    return values, missing


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return n, None, None
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    return n, mean, std


def compare_test(label, a, b):
    """Run our welch_t_test, run scipy's, print both."""
    if len(a) < 2 or len(b) < 2:
        print(f"  {label}: insufficient data (n_a={len(a)}, n_b={len(b)})")
        return
    diff = float(np.mean(a) - np.mean(b))
    t_ours, df_ours, p_ours = welch_t_test(a, b)
    d_ours = cohens_d(a, b)
    if HAVE_SCIPY:
        res = _scipy_stats.ttest_ind(a, b, equal_var=False)
        t_sp, p_sp = float(res.statistic), float(res.pvalue)
        agree = (abs(t_ours - t_sp) < 1e-3 and abs(p_ours - p_sp) < 1e-4)
        flag = "OK" if agree else "MISMATCH"
        print(f"  {label}")
        print(f"    diff = {diff:+.4f}")
        print(f"    in-house : t = {t_ours:.4f}  df = {df_ours:.2f}  "
              f"p = {p_ours:.6g}  d = {d_ours:.3f}")
        print(f"    scipy    : t = {t_sp:.4f}                      "
              f"p = {p_sp:.6g}")
        print(f"    => {flag}")
    else:
        print(f"  {label}: diff={diff:+.4f}  t={t_ours:.4f}  df={df_ours:.2f}  "
              f"p={p_ours:.6g}  d={d_ours:.3f}  (scipy unavailable)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./results")
    parser.add_argument("--critical_seeds", default="0,2,4,6,8,10,12,14",
                        help="Comma-separated seeds for the 4 critical cells (n=8)")
    parser.add_argument("--baseline_seeds", default="0,2,4",
                        help="Comma-separated seeds for the other cells (n=3)")
    args = parser.parse_args()

    SC = [int(s) for s in args.critical_seeds.split(",")]
    SB = [int(s) for s in args.baseline_seeds.split(",")]
    R = args.root

    # ----- Cells loaded for the manuscript Section 5 + Section 6 -----
    cells = {
        # name -> list of subdirs
        "Centralized (no privacy)":        [f"exp0_s{s}" for s in SB],
        "Hierarchical no-DP":              [f"exp1_s{s}" for s in SB],
        "Fixed-DP   sigma=0.0":            [f"exp2_sigma_0.00_s{s}" for s in SB],
        "Fixed-DP   sigma=0.1":            [f"exp2_sigma_0.10_s{s}" for s in SC],
        "Fixed-DP   sigma=1.0":            [f"exp2_sigma_1.00_s{s}" for s in SC],
        "Adaptive-DP sigma_base=0.1":      [f"exp3_both_sb_0.10_s{s}" for s in SC],
        "Adaptive-DP sigma_base=0.5":      [f"exp3_both_sb_0.50_s{s}" for s in SB],
        "Adaptive-DP sigma_base=1.0":      [f"exp3_both_sb_1.00_s{s}" for s in SC],
        "Ablation: deadline-only @ 0.5":   [f"exp3_deadline_sb_0.50_s{s}" for s in SB],
        "Ablation: density-only  @ 0.5":   [f"exp3_density_sb_0.50_s{s}"  for s in SB],
        "Independent sigma=0.0":           [f"exp4_v2_sigma_0.00_s{s}" for s in SB],
        "Independent sigma=0.1":           [f"exp4_v2_sigma_0.10_s{s}" for s in SB],
        "Independent sigma=1.0":           [f"exp4_v2_sigma_1.00_s{s}" for s in SB],
    }

    print("=" * 96)
    print(f"Verifying Section 5 and 6 statistics  |  root = {R}")
    print(f"Critical seeds (n=8) = {SC}")
    print(f"Baseline seeds (n=3) = {SB}")
    print("=" * 96)

    loaded = {}
    print(f"\n{'cell':<36}{'n':>4}{'mean':>10}{'std':>10}{'note':>30}")
    print("-" * 96)
    for cell_name, subdirs in cells.items():
        vals, missing = load_cell(R, subdirs)
        n, mean, std = summarize(vals)
        note = ""
        if missing:
            note = f"missing: {len(missing)} of {len(subdirs)}"
        if n == 0:
            print(f"{cell_name:<36}{n:>4}{'—':>10}{'—':>10}{note:>30}")
            continue
        print(f"{cell_name:<36}{n:>4}{mean:>10.4f}{std:>10.4f}{note:>30}")
        loaded[cell_name] = vals

    # ----- Pairwise tests reported in the manuscript -----
    print()
    print("=" * 96)
    print("Pairwise statistical tests (in-house vs scipy)")
    print("=" * 96)

    pairs = [
        # (label, key_a, key_b)
        ("Hierarchical vs Centralized (no privacy)",
         "Hierarchical no-DP", "Centralized (no privacy)"),
        ("Hierarchical vs Independent (no privacy)",
         "Hierarchical no-DP", "Independent sigma=0.0"),
        ("Adaptive-DP vs Fixed-DP @ sigma=0.1  (critical, n=8 each)",
         "Adaptive-DP sigma_base=0.1", "Fixed-DP   sigma=0.1"),
        ("Adaptive-DP vs Fixed-DP @ sigma=1.0  (critical, n=8 each)",
         "Adaptive-DP sigma_base=1.0", "Fixed-DP   sigma=1.0"),
        ("Fixed-DP vs Independent @ sigma=0.1",
         "Fixed-DP   sigma=0.1", "Independent sigma=0.1"),
        ("Fixed-DP vs Independent @ sigma=1.0",
         "Fixed-DP   sigma=1.0", "Independent sigma=1.0"),
        ("Adaptive-DP vs Independent @ sigma=1.0",
         "Adaptive-DP sigma_base=1.0", "Independent sigma=1.0"),
        ("Ablation: deadline-only vs both @ 0.5",
         "Ablation: deadline-only @ 0.5", "Adaptive-DP sigma_base=0.5"),
        ("Ablation: density-only vs both @ 0.5",
         "Ablation: density-only  @ 0.5", "Adaptive-DP sigma_base=0.5"),
    ]
    for label, ka, kb in pairs:
        if ka not in loaded or kb not in loaded:
            print(f"\n  SKIP: {label}  (cell missing)")
            continue
        print()
        compare_test(label, loaded[ka], loaded[kb])

    print()
    print("=" * 96)
    if HAVE_SCIPY:
        print("All comparisons cross-validated against scipy.stats.ttest_ind.")
    else:
        print("Install scipy to cross-validate. Currently only the in-house "
              "implementation was used.")
    print("Verification complete.")


if __name__ == "__main__":
    main()
