"""
Experiment 5: Pareto frontier aggregation, statistics, and headline figure.

Paper 1 final aggregation script. No new training; reads metrics.npz files
from earlier experiment runs and produces:

    1. results_table.csv       per-method, per-sigma final-window summary
    2. statistical_tests.csv   pairwise Welch's t-tests + Cohen's d + 95% bootstrap CI
    3. pareto_frontier.png     headline figure: all methods overlaid vs per-step epsilon
    4. ablation_bar.png        secondary figure: Exp 3 rule ablation (deadline / density / both)
    5. results_table.tex       LaTeX-ready table for the paper

Final-window = last 10% of training updates, averaged across N_SEEDS_PER_CFG
seeds per configuration. All statistics use these per-seed final-window scalars.

Expected directory layout (adjust ROOT if your run dirs are elsewhere):
    ROOT/
      exp0_s{0,2,4}/                          # Centralized (no privacy)
      exp1_s{0,2,4}/                          # Hierarchical (no privacy)
      exp2_sigma_{0.00,0.10,1.00}_s{0,2,4}/   # Fixed-DP at sigmas
      exp3_both_sb_{0.10,0.50,1.00}_s{0,2,4}/ # Adaptive-DP (both rules)
      exp3_deadline_sb_0.50_s{0,2,4}/         # Ablation: deadline only
      exp3_density_sb_0.50_s{0,2,4}/          # Ablation: density only
      exp4_v2_sigma_{0.00,0.10,1.00}_s{0,2,4}/# Independent partial-view + local DP

If a run directory is missing, the script logs a warning and skips it. This
means you can run the script even if some runs aren't finished yet, and rerun
once they are.

Run:
    python experiment_5_pareto.py
    python experiment_5_pareto.py --root ./results
"""

import argparse
import csv
import math
import os
import warnings

import numpy as np

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SEEDS_BASELINE = [0, 2, 4]                          # used for non-critical cells (n=3)
SEEDS_CRITICAL = [0, 2, 4, 6, 8, 10, 12, 14]        # critical pairwise cells (n=8)
FINAL_FRACTION = 0.10
BOOTSTRAP_ITERS = 10_000
BOOTSTRAP_CI = 0.95


def per_step_epsilon(sigma: float, delta: float = 1e-5, sensitivity: float = 1.0) -> float:
    """Per-query (epsilon, delta)-DP guarantee of the Gaussian mechanism."""
    if sigma <= 0:
        return float("inf")
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / sigma


# ----------------------------------------------------------------------------
# Run registry. Each entry: (method_label, sigma_or_sigma_base, list_of_paths)
# ----------------------------------------------------------------------------
def build_registry(root: str):
    # Use n=8 seeds for the four critical pairwise comparison cells.
    # All other cells stay at n=3.
    SC = SEEDS_CRITICAL
    SB = SEEDS_BASELINE
    R = {
        # Centralized (no privacy, no hierarchy)
        ("Centralized", 0.0): [f"{root}/exp0_s{s}" for s in SB],
        # Hierarchical, no privacy
        ("Hierarchical", 0.0): [f"{root}/exp1_s{s}" for s in SB],
        # Fixed DP on hierarchical
        ("Fixed-DP", 0.0): [f"{root}/exp2_sigma_0.00_s{s}" for s in SB],
        ("Fixed-DP", 0.1): [f"{root}/exp2_sigma_0.10_s{s}" for s in SC],   # critical
        ("Fixed-DP", 1.0): [f"{root}/exp2_sigma_1.00_s{s}" for s in SC],   # critical
        # Adaptive DP on hierarchical (both rules)
        ("Adaptive-DP", 0.1): [f"{root}/exp3_both_sb_0.10_s{s}" for s in SC],  # critical
        ("Adaptive-DP", 0.5): [f"{root}/exp3_both_sb_0.50_s{s}" for s in SB],
        ("Adaptive-DP", 1.0): [f"{root}/exp3_both_sb_1.00_s{s}" for s in SC],  # critical
        # Independent partial-view + local DP
        ("Independent", 0.0): [f"{root}/exp4_v2_sigma_0.00_s{s}" for s in SB],
        ("Independent", 0.1): [f"{root}/exp4_v2_sigma_0.10_s{s}" for s in SB],
        ("Independent", 1.0): [f"{root}/exp4_v2_sigma_1.00_s{s}" for s in SB],
    }
    ABL = {
        ("Ablation: deadline only", 0.5): [
            f"{root}/exp3_deadline_sb_0.50_s{s}" for s in SB
        ],
        ("Ablation: density only", 0.5): [
            f"{root}/exp3_density_sb_0.50_s{s}" for s in SB
        ],
    }
    return R, ABL


# ----------------------------------------------------------------------------
# Loaders & summaries
# ----------------------------------------------------------------------------
def load_final_window(path: str, metric: str):
    npz_path = os.path.join(path, "metrics.npz")
    if not os.path.exists(npz_path):
        return None
    data = np.load(npz_path, allow_pickle=True)
    if metric not in data.files:
        return None
    arr = data[metric]
    n_final = max(1, int(len(arr) * FINAL_FRACTION))
    return float(arr[-n_final:].mean())


def summarize(paths, metric: str):
    """Return (mean, std, n, per_seed_list, missing_paths) for `metric`."""
    vals = []
    missing = []
    for p in paths:
        v = load_final_window(p, metric)
        if v is None:
            missing.append(p)
        else:
            vals.append(v)
    if not vals:
        return None, None, 0, [], missing
    arr = np.asarray(vals)
    return arr.mean(), arr.std(ddof=0), len(arr), vals, missing


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def welch_t_test(a: list, b: list):
    """Welch's two-sample t-test (unequal variance), two-sided.
    Returns (t, df, p). Pure NumPy + math; no scipy dependency.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None, None, None
    ma, mb = a.mean(), b.mean()
    va = a.var(ddof=1)
    vb = b.var(ddof=1)
    se = math.sqrt(va / na + vb / nb)
    if se == 0.0:
        return float("inf") if ma != mb else 0.0, None, 0.0 if ma != mb else 1.0
    t = (ma - mb) / se
    # Welch–Satterthwaite df
    num = (va / na + vb / nb) ** 2
    den = ((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1)
    df = num / den if den > 0 else (na + nb - 2)
    # Two-sided p from t and df via incomplete beta (regularized)
    # Using survival of |t|: p = 2 * (1 - cdf_t(|t|, df))
    p = 2.0 * _student_t_sf(abs(t), df)
    return t, df, p


def _student_t_sf(t: float, df: float) -> float:
    """Survival function (1-CDF) of Student's t with `df` degrees of freedom.

    Uses the regularized incomplete beta identity:
        P(T > t) = 0.5 * I_x(df/2, 1/2)  with x = df / (df + t^2),  for t > 0.

    For t = 0 the survival function equals exactly 0.5 by symmetry.
    For t < 0 we use P(T > t) = 1 - P(T > |t|).
    """
    if t == 0.0:
        return 0.5
    if t < 0.0:
        return 1.0 - _student_t_sf(-t, df)
    x = df / (df + t * t)
    return 0.5 * _regularized_betainc(df / 2.0, 0.5, x)


def _regularized_betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b).

    Numerical Recipes (Sec. 6.4): the continued fraction representation
    converges rapidly when x is small relative to a/(a+b); otherwise we
    use the symmetry I_x(a,b) = 1 - I_{1-x}(b,a) and swap the arguments
    so the recursive call is in the convergent region.

    Note: by swapping (a,b) -> (b,a) and (x) -> (1-x), the cutoff
        (a+1)/(a+b+2) becomes (b+1)/(a+b+2), and the new x' = 1-x.
    If x was in the upper region (x >= (a+1)/(a+b+2)), then
    x' = 1-x <= 1 - (a+1)/(a+b+2) = (b+1)/(a+b+2), i.e. x' is in the
    LOWER region of the swapped problem. So the recursive call always
    lands in the convergent (continued-fraction) branch and terminates
    after exactly one swap.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x < (a + 1.0) / (a + b + 2.0):
        # Convergent region: compute via continued fraction
        lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
        log_front = a * math.log(x) + b * math.log(1 - x) - lbeta
        front = math.exp(log_front) / a
        cf = _betacf(a, b, x)
        return front * cf
    # Symmetric region: swap arguments. By the analysis in the docstring,
    # the swapped problem (b, a, 1-x) is guaranteed to be in the
    # convergent region, so this recurses exactly once.
    lbeta = math.lgamma(b) + math.lgamma(a) - math.lgamma(a + b)
    log_front = b * math.log(1 - x) + a * math.log(x) - lbeta
    front = math.exp(log_front) / b
    cf = _betacf(b, a, 1.0 - x)
    return 1.0 - front * cf


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 1e-12) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def cohens_d(a, b):
    """Cohen's d with pooled SD (unbiased Hedges correction omitted at this n)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    pooled = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if pooled == 0.0:
        return float("inf") if a.mean() != b.mean() else 0.0
    return (a.mean() - b.mean()) / pooled


def bootstrap_ci(values, n_iter: int = BOOTSTRAP_ITERS, ci: float = BOOTSTRAP_CI, seed: int = 0):
    """Percentile bootstrap CI for the mean.
    With n=3 this is wide and approximate; report alongside std for honesty."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_iter, n))
    samples = arr[idx]
    means = samples.mean(axis=1)
    lo = float(np.quantile(means, (1 - ci) / 2))
    hi = float(np.quantile(means, 1 - (1 - ci) / 2))
    return lo, hi


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="./results")
    parser.add_argument("--out", type=str, default="./paper1_aggregated")
    parser.add_argument("--metric", type=str, default="all_tasks_done_rate",
                        choices=[
                            "all_tasks_done_rate",
                            "task_completion",
                            "collisions_per_step",
                            "deadline_failure_rate",
                        ])
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    REG, ABL = build_registry(args.root)

    # ------------- Aggregate ------------------------------------------------
    rows = []
    per_cfg_vals = {}
    for (method, sigma), paths in REG.items():
        mean, std, n, vals, missing = summarize(paths, args.metric)
        if missing:
            for m in missing:
                warnings.warn(f"  Missing run: {m}")
        if mean is None:
            continue
        per_cfg_vals[(method, sigma)] = vals
        lo, hi = bootstrap_ci(vals)
        eps = per_step_epsilon(sigma)
        rows.append({
            "method": method,
            "sigma": sigma,
            "epsilon_per_step": eps,
            "mean": mean,
            "std": std,
            "n": n,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "values": vals,
        })

    abl_rows = []
    abl_vals = {}
    for (label, sigma), paths in ABL.items():
        mean, std, n, vals, missing = summarize(paths, args.metric)
        if missing:
            for m in missing:
                warnings.warn(f"  Missing ablation run: {m}")
        if mean is None:
            continue
        abl_vals[(label, sigma)] = vals
        abl_rows.append({"method": label, "sigma": sigma, "mean": mean,
                         "std": std, "n": n, "values": vals})

    # ------------- Print + CSV ----------------------------------------------
    print("=" * 96)
    print(f"Aggregated results  (metric = {args.metric},  "
          f"N seeds: critical cells = {len(SEEDS_CRITICAL)}, others = {len(SEEDS_BASELINE)})")
    print("=" * 96)
    print(f"{'method':<24}{'sigma':>8}{'eps/step':>12}{'mean':>10}{'std':>10}{'95% CI':>22}{'n':>4}")
    print("-" * 96)
    for r in rows:
        ci_str = f"[{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]" if r['ci95_lo'] is not None else "—"
        eps_str = "inf" if math.isinf(r["epsilon_per_step"]) else f"{r['epsilon_per_step']:.3f}"
        print(f"{r['method']:<24}{r['sigma']:>8.2f}{eps_str:>12}"
              f"{r['mean']:>10.4f}{r['std']:>10.4f}{ci_str:>22}{r['n']:>4}")

    csv_path = os.path.join(args.out, "results_table.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "sigma", "epsilon_per_step",
                    "mean", "std", "ci95_lo", "ci95_hi", "n", "values"])
        for r in rows:
            eps_str = "inf" if math.isinf(r["epsilon_per_step"]) else f"{r['epsilon_per_step']:.6f}"
            w.writerow([r["method"], r["sigma"], eps_str,
                        f"{r['mean']:.6f}", f"{r['std']:.6f}",
                        f"{r['ci95_lo']:.6f}" if r['ci95_lo'] is not None else "",
                        f"{r['ci95_hi']:.6f}" if r['ci95_hi'] is not None else "",
                        r["n"], ";".join(f"{v:.6f}" for v in r["values"])])
    print(f"\nResults CSV: {csv_path}")

    # ------------- Ablation table ------------------------------------------
    if abl_rows:
        print()
        print("=" * 96)
        print("Adaptive-DP rule ablations  (sigma_base = 0.5)")
        print("=" * 96)
        print(f"{'method':<28}{'mean':>10}{'std':>10}{'n':>4}")
        for r in abl_rows:
            print(f"{r['method']:<28}{r['mean']:>10.4f}{r['std']:>10.4f}{r['n']:>4}")
        # Also reference (Adaptive-DP, 0.5) = both
        if ("Adaptive-DP", 0.5) in per_cfg_vals:
            both_vals = per_cfg_vals[("Adaptive-DP", 0.5)]
            print(f"{'Adaptive-DP (both rules)':<28}{np.mean(both_vals):>10.4f}{np.std(both_vals):>10.4f}{len(both_vals):>4}")

    # ------------- Pairwise statistical tests -------------------------------
    print()
    print("=" * 96)
    print("Pairwise comparisons (Welch t-test + Cohen's d), key matched-budget cells")
    print("=" * 96)

    pairs_to_test = [
        # (label_a, key_a, label_b, key_b)
        ("Hierarchical vs Centralized", ("Hierarchical", 0.0), ("Centralized", 0.0)),
        ("Hierarchical vs Independent (no priv)", ("Hierarchical", 0.0), ("Independent", 0.0)),
        ("Adaptive-DP vs Fixed-DP @ sigma=0.1", ("Adaptive-DP", 0.1), ("Fixed-DP", 0.1)),
        ("Adaptive-DP vs Fixed-DP @ sigma=1.0", ("Adaptive-DP", 1.0), ("Fixed-DP", 1.0)),
        ("Fixed-DP vs Independent @ sigma=0.1", ("Fixed-DP", 0.1), ("Independent", 0.1)),
        ("Fixed-DP vs Independent @ sigma=1.0", ("Fixed-DP", 1.0), ("Independent", 1.0)),
        ("Adaptive-DP vs Independent @ sigma=1.0", ("Adaptive-DP", 1.0), ("Independent", 1.0)),
    ]

    stats_rows = []
    print(f"{'comparison':<46}{'diff':>9}{'t':>9}{'df':>7}{'p':>10}{'cohen d':>10}")
    for label, key_a, key_b in pairs_to_test:
        if key_a not in per_cfg_vals or key_b not in per_cfg_vals:
            continue
        a, b = per_cfg_vals[key_a], per_cfg_vals[key_b]
        diff = np.mean(a) - np.mean(b)
        t, df, p = welch_t_test(a, b)
        d = cohens_d(a, b)
        print(f"{label:<46}{diff:>9.4f}{t:>9.3f}{df:>7.2f}{p:>10.4g}{d:>10.3f}")
        stats_rows.append({"comparison": label, "diff": diff, "t": t, "df": df, "p": p, "d": d})

    # Ablation comparisons (which rule)
    if abl_vals:
        print()
        print("=" * 96)
        print("Ablation comparisons  (sigma_base = 0.5)")
        print("=" * 96)
        both_key = ("Adaptive-DP", 0.5)
        if both_key in per_cfg_vals:
            both = per_cfg_vals[both_key]
            for (label, _), vals in abl_vals.items():
                diff = np.mean(vals) - np.mean(both)
                t, df, p = welch_t_test(vals, both)
                d = cohens_d(vals, both)
                print(f"{label + ' vs both':<46}{diff:>9.4f}{t:>9.3f}{df:>7.2f}{p:>10.4g}{d:>10.3f}")
                stats_rows.append({"comparison": label + " vs both", "diff": diff,
                                   "t": t, "df": df, "p": p, "d": d})

    stats_csv = os.path.join(args.out, "statistical_tests.csv")
    with open(stats_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "mean_diff", "t", "df", "p_two_sided", "cohens_d"])
        for r in stats_rows:
            w.writerow([r["comparison"],
                        f"{r['diff']:.6f}",
                        f"{r['t']:.6f}" if r['t'] is not None else "",
                        f"{r['df']:.4f}" if r['df'] is not None else "",
                        f"{r['p']:.6f}" if r['p'] is not None else "",
                        f"{r['d']:.6f}" if r['d'] is not None else ""])
    print(f"\nStats CSV:   {stats_csv}")

    # ------------- LaTeX table ----------------------------------------------
    tex_path = os.path.join(args.out, "results_table.tex")
    with open(tex_path, "w") as f:
        f.write("% Auto-generated by experiment_5_pareto.py\n")
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\caption{Paper 1 final results. Metric: episode all-tasks-done rate "
                "(higher = better). $\\epsilon$ is the per-step Gaussian DP "
                "guarantee at $\\delta = 10^{-5}$, $\\Delta = 1$. "
                "Critical pairwise cells (Fixed-DP and Adaptive-DP at "
                "$\\sigma \\in \\{0.1, 1.0\\}$) use $n = 8$ seeds; other rows "
                "use $n = 3$. Mean $\\pm$ std reported.}\n")
        f.write("\\label{tab:paper1_main}\n")
        f.write("\\small\n")
        f.write("\\begin{tabular}{lrrr}\n\\hline\n")
        f.write("Method & $\\sigma$ & $\\epsilon$/step & all\\_tasks\\_done \\\\\n\\hline\n")
        for r in rows:
            sigma_str = "—" if r["sigma"] == 0.0 and r["method"] in ("Centralized", "Hierarchical") else f"{r['sigma']:.2f}"
            eps_str = "$\\infty$" if math.isinf(r["epsilon_per_step"]) else f"{r['epsilon_per_step']:.2f}"
            f.write(f"{r['method']} & {sigma_str} & {eps_str} & "
                    f"${r['mean']:.3f} \\pm {r['std']:.3f}$ \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    print(f"LaTeX table: {tex_path}")

    # ------------- Plots ----------------------------------------------------
    try:
        import matplotlib.pyplot as plt

        # ---- Headline: Pareto frontier ----
        # Group rows by method, sort by epsilon
        method_curves = {}
        for r in rows:
            method_curves.setdefault(r["method"], []).append(r)
        for m in method_curves:
            method_curves[m].sort(key=lambda r: r["epsilon_per_step"])

        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        colors = {
            "Centralized": "#7f7f7f",
            "Hierarchical": "#1f77b4",
            "Fixed-DP": "#d62728",
            "Adaptive-DP": "#2ca02c",
            "Independent": "#ff7f0e",
        }
        markers = {
            "Centralized": "s",
            "Hierarchical": "*",
            "Fixed-DP": "o",
            "Adaptive-DP": "D",
            "Independent": "^",
        }

        for method, rs in method_curves.items():
            xs, ys, lows, highs = [], [], [], []
            for r in rs:
                eps = r["epsilon_per_step"]
                # Plot inf at the right side (no-privacy column)
                x = 1e3 if math.isinf(eps) else eps
                xs.append(x)
                ys.append(r["mean"])
                lows.append(r["ci95_lo"] if r["ci95_lo"] is not None else r["mean"])
                highs.append(r["ci95_hi"] if r["ci95_hi"] is not None else r["mean"])
            xs = np.array(xs); ys = np.array(ys)
            lows = np.array(lows); highs = np.array(highs)
            ax.plot(xs, ys, marker=markers.get(method, "o"), color=colors.get(method, "k"),
                    linewidth=1.8, markersize=9, label=method)
            ax.fill_between(xs, lows, highs, color=colors.get(method, "k"), alpha=0.12)

        ax.set_xscale("log")
        ax.set_xlabel(r"Per-step privacy budget  $\epsilon$  (log scale; larger = less privacy)")
        ax.set_ylabel("All-tasks-done rate")
        ax.set_title("Privacy–utility Pareto frontier: multi-robot warehouse coordination")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_ylim(0.5, 1.05)
        # Annotate adaptive vs fixed gaps
        for sigma in [0.1, 1.0]:
            fd = per_cfg_vals.get(("Fixed-DP", sigma))
            ad = per_cfg_vals.get(("Adaptive-DP", sigma))
            if fd and ad:
                eps = per_step_epsilon(sigma)
                gap = np.mean(ad) - np.mean(fd)
                ax.annotate(f"+{gap*100:.1f} pp",
                            xy=(eps, np.mean(ad)),
                            xytext=(eps * 1.4, np.mean(ad) + 0.025),
                            fontsize=9, color=colors["Adaptive-DP"],
                            arrowprops=dict(arrowstyle="->", color=colors["Adaptive-DP"], lw=0.8))
        ax.legend(loc="lower right", fontsize=10)
        plt.tight_layout()
        out_path = os.path.join(args.out, "pareto_frontier.png")
        plt.savefig(out_path, dpi=140)
        plt.close(fig)
        print(f"\nPareto plot: {out_path}")

        # ---- Ablation bar chart ----
        if abl_vals and ("Adaptive-DP", 0.5) in per_cfg_vals:
            fig, ax = plt.subplots(figsize=(7.0, 4.0))
            cells = []
            # Fixed-DP at 0.5 if available, else skip
            if ("Fixed-DP", 0.5) in per_cfg_vals:
                cells.append(("Fixed-DP (no adaptation)", per_cfg_vals[("Fixed-DP", 0.5)]))
            for (label, _), vals in abl_vals.items():
                cells.append((label, vals))
            cells.append(("Adaptive-DP (both rules)", per_cfg_vals[("Adaptive-DP", 0.5)]))

            labels = [c[0] for c in cells]
            means = [np.mean(c[1]) for c in cells]
            stds = [np.std(c[1]) for c in cells]
            xs = np.arange(len(cells))
            ax.bar(xs, means, yerr=stds, capsize=4,
                   color=["#d62728", "#9467bd", "#8c564b", "#2ca02c"][:len(cells)])
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
            ax.set_ylabel("All-tasks-done rate")
            ax.set_title(r"Adaptive-DP rule ablation  ($\sigma_{\text{base}} = 0.5$)")
            ax.grid(True, axis="y", alpha=0.3)
            ax.set_ylim(0.5, 0.85)
            plt.tight_layout()
            ablation_path = os.path.join(args.out, "ablation_bar.png")
            plt.savefig(ablation_path, dpi=140)
            plt.close(fig)
            print(f"Ablation plot: {ablation_path}")

    except ImportError:
        print("(matplotlib not installed — skipping plots)")

    print()
    print("Done.")


if __name__ == "__main__":
    main()
