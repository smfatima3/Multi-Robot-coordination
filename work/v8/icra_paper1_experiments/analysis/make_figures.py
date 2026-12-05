from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_layer_sensitivity(path: Path, out: Path) -> None:
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for layer, sub in df.groupby("layer"):
        g = sub.groupby("diagnostic_std")["throughput_mean"].agg(["mean", "sem"]).reset_index()
        ax.errorbar(g["diagnostic_std"], g["mean"], yerr=1.96 * g["sem"].fillna(0), marker="o", label=layer)
    ax.set_xlabel("Additional Gaussian standard deviation")
    ax.set_ylabel("Warehouse throughput")
    ax.legend(frameon=False)
    save(fig, out)


def fig_frontier(path: Path, out: Path) -> None:
    df = pd.read_csv(path)
    df = df[df["method"] != "clean"].copy()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for method, sub in df.groupby("method"):
        g = sub.groupby("epsilon_window")["throughput_mean"].agg(["mean", "sem"]).reset_index().sort_values("epsilon_window")
        ax.errorbar(g["epsilon_window"], g["mean"], yerr=1.96 * g["sem"].fillna(0), marker="o", label=method)
    ax.set_xlabel("Composed epsilon for declared privacy window")
    ax.set_ylabel("Warehouse throughput")
    ax.legend(frameon=False)
    save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures only from experiment summaries.")
    parser.add_argument("--layer-summary", default="results/phase_a/single_layer/summary.csv")
    parser.add_argument("--frontier-summary", default="results/phase_b/frontier/summary.csv")
    parser.add_argument("--output-dir", default="paper/figures")
    args = parser.parse_args()
    out = ROOT / args.output_dir
    layer = ROOT / args.layer_summary
    frontier = ROOT / args.frontier_summary
    if not layer.exists() or not frontier.exists():
        raise FileNotFoundError("Both layer and frontier summaries are required")
    if layer.exists():
        fig_layer_sensitivity(layer, out / "fig_layer_sensitivity.pdf")
    if frontier.exists():
        fig_frontier(frontier, out / "fig_privacy_utility_frontier.pdf")
    print(out)


if __name__ == "__main__":
    main()
