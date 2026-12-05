"""
Verify the Section 7 (Byzantine robustness) statistics against scipy.

Reads per-seed all-tasks-done rates from the metrics.npz files written by
experiment_6_byzantine.py (which stores six conditions per seed: clean,
Byzantine, Byzantine+trim, for each of Fixed-DP and Adaptive-DP).

Computes:
  - Per-condition mean and standard deviation
  - Five pairwise Welch t-tests (the 4 in the manuscript + 1 cross-method)
  - Cohen's d for each pairwise test

Each test is computed with BOTH the in-house implementation from
experiment_5_pareto.py AND scipy.stats.ttest_ind(equal_var=False). The
two columns must agree to many decimal places; if they don't, the
script flags MISMATCH.

No hardcoded experimental values. Every number is read from disk.

Usage
-----
    python verify_section_7.py
    python verify_section_7.py --root ./results
    python verify_section_7.py --seeds 0,2,4,6,8,10,12,14,16,18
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_5_pareto import welch_t_test, cohens_d


CONDITIONS = [
    # (display label, method field, byzantine field, defense_trim field)
    ("Fixed-DP   clean",     "Fixed-DP",    False, False),
    ("Fixed-DP   byzantine", "Fixed-DP",    True,  False),
    ("Fixed-DP   byz+trim",  "Fixed-DP",    True,  True),
    ("Adaptive-DP clean",     "Adaptive-DP", False, False),
    ("Adaptive-DP byzantine", "Adaptive-DP", True,  False),
    ("Adaptive-DP byz+trim",  "Adaptive-DP", True,  True),
]


def load_seed(root: str, seed: int):
    """Return list of 6 per-condition dicts for one seed, or None if missing."""
    npz_path = os.path.join(root, f"exp6_byz_s{seed}", "metrics.npz")
    if not os.path.exists(npz_path):
        return None
    data = np.load(npz_path, allow_pickle=True)
    if "results" not in data.files:
        return None
    return list(data["results"])


def find_condition(conds: list, method: str, byzantine: bool, defense_trim: bool):
    """Return the all_tasks_done_rate for the condition matching the flags."""
    for c in conds:
        if (c["method"] == method
                and bool(c["byzantine"]) == byzantine
                and bool(c["defense_trim"]) == defense_trim):
            return float(c["all_tasks_done_rate"])
    return None


def compare_test(label, a, b):
    if len(a) < 2 or len(b) < 2:
        print(f"  {label}: insufficient data (n_a={len(a)}, n_b={len(b)})")
        return
    diff = float(np.mean(a) - np.mean(b))
    t_o, df_o, p_o = welch_t_test(a, b)
    d_o = cohens_d(a, b)
    print(f"  {label}")
    print(f"    diff       = {diff:+.4f}")
    print(f"    in-house   : t = {t_o:.4f}  df = {df_o:.2f}  "
          f"p = {p_o:.6g}  d = {d_o:.3f}")
    if HAVE_SCIPY:
        res = _scipy_stats.ttest_ind(a, b, equal_var=False)
        t_s, p_s = float(res.statistic), float(res.pvalue)
        agree = (abs(t_o - t_s) < 1e-3 and abs(p_o - p_s) < 1e-4)
        flag = "OK" if agree else "MISMATCH"
        print(f"    scipy      : t = {t_s:.4f}                      "
              f"p = {p_s:.6g}")
        print(f"    => {flag}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./results")
    parser.add_argument("--seeds", default="0,2,4,6,8,10,12,14,16,18")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    R = args.root

    # ----- Collect per-condition per-seed values -----
    cell_values = {label: [] for (label, _, _, _) in CONDITIONS}
    missing_seeds = []
    for s in seeds:
        conds = load_seed(R, s)
        if conds is None:
            missing_seeds.append(s)
            continue
        for label, method, byz, dft in CONDITIONS:
            v = find_condition(conds, method, byz, dft)
            if v is None:
                print(f"  WARNING: seed {s} missing condition {label}")
                continue
            cell_values[label].append(v)

    print("=" * 96)
    print(f"Verifying Section 7 (Byzantine) statistics  |  root = {R}")
    print(f"Seeds requested = {seeds}")
    print(f"Seeds loaded    = {[s for s in seeds if s not in missing_seeds]}")
    if missing_seeds:
        print(f"Seeds MISSING   = {missing_seeds}")
    print("=" * 96)

    # ----- Per-condition summary -----
    print(f"\n{'condition':<26}{'n':>4}{'mean':>10}{'std':>10}{'per-seed (first 4)':>28}")
    print("-" * 96)
    for (label, _, _, _) in CONDITIONS:
        vals = cell_values[label]
        if len(vals) < 2:
            print(f"{label:<26}{len(vals):>4}  insufficient")
            continue
        arr = np.asarray(vals)
        head = ",".join(f"{v:.3f}" for v in vals[:4])
        print(f"{label:<26}{len(vals):>4}{arr.mean():>10.4f}"
              f"{arr.std(ddof=1):>10.4f}{head:>28}")

    # ----- Pairwise tests -----
    pairs = [
        ("Fixed-DP   : Clean vs Byzantine            (attack effect)",
         "Fixed-DP   clean", "Fixed-DP   byzantine"),
        ("Fixed-DP   : Byzantine vs Byz+trim         (defense recovery)",
         "Fixed-DP   byz+trim", "Fixed-DP   byzantine"),
        ("Adaptive-DP: Clean vs Byzantine            (attack effect)",
         "Adaptive-DP clean", "Adaptive-DP byzantine"),
        ("Adaptive-DP: Byzantine vs Byz+trim         (defense recovery)",
         "Adaptive-DP byz+trim", "Adaptive-DP byzantine"),
        ("Cross-method: Adaptive vs Fixed (both under Byzantine attack)",
         "Adaptive-DP byzantine", "Fixed-DP   byzantine"),
    ]
    print()
    print("=" * 96)
    print("Pairwise statistical tests (in-house vs scipy)")
    print("=" * 96)
    for label, ka, kb in pairs:
        if len(cell_values[ka]) < 2 or len(cell_values[kb]) < 2:
            print(f"\n  SKIP: {label}  (insufficient data)")
            continue
        print()
        compare_test(label, cell_values[ka], cell_values[kb])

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
