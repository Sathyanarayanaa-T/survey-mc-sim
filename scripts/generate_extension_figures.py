#!/usr/bin/env python3
"""Generate publication figures for extension analyses (A1, A2, A3).

Produces:
- figure_ext1_calibrated_null_distributions.png
- figure_ext2_interaction_null_screening.png
- figure_ext3_stability_selection_profiles.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

RESULTS_DIR = repo_root / "results"
TABLES_DIR = repo_root / "report" / "tables"
FIGURES_DIR = repo_root / "report" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Publication styling
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13,
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
})


def plot_figure_ext1a(dpi: int = 300) -> Path:
    """Plot calibrated null p-value CDF for H1 Block Test as standalone figure."""
    shard_base = RESULTS_DIR / "ext_a1_h1_null_base_n183.parquet"
    shard_survey = RESULTS_DIR / "ext_a1_h1_null_survey_n183.parquet"

    df_base = pd.read_parquet(shard_base)
    df_survey = pd.read_parquet(shard_survey)

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=dpi)

    p_base = np.sort(df_base["p_f"].values)
    p_survey = np.sort(df_survey["p_f"].values)
    ecdf = np.linspace(0, 1, len(p_base))

    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Ideal Uniform Null (Type I = alpha)")
    ax.plot(p_base, ecdf, color="#1f77b4", lw=2.2, label="Base Null DGP (n=183, R=5,000)")
    ax.plot(p_survey, ecdf, color="#d62728", lw=2.2, label="Survey-Calibrated DGP (n=183, R=5,000)")

    # Mark survey empirical p-value = 0.0181
    p_emp = 0.0181
    cal_base = float(np.mean(p_base <= p_emp))
    cal_survey = float(np.mean(p_survey <= p_emp))

    ax.axvline(p_emp, color="purple", ls=":", lw=1.8, label=f"Observed Survey p = {p_emp:.4f}")
    ax.axvline(0.05, color="grey", ls="-.", alpha=0.8, label="Nominal alpha = 0.05")

    ax.set_xlim(-0.005, 0.20)
    ax.set_ylim(-0.005, 0.25)
    ax.set_xlabel("Simulated Hierarchical F-Test p-Value")
    ax.set_ylabel("Empirical Cumulative Probability")
    ax.set_title("Calibrated Null Distribution for H1 Block Test (n = 183, R = 5,000)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.95)

    # Informative annotation text box
    ax.text(
        0.025, 0.045,
        f"Calibrated Empirical p-Value:\n"
        f"  Base DGP Null:       p = {cal_base:.4f} (MCSE ±0.0024)\n"
        f"  Survey-Calibrated:   p = {cal_survey:.4f} (MCSE ±0.0022)\n"
        f"Nominal Rejection Rate (at alpha=0.05):\n"
        f"  Base DGP Null:       {np.mean(p_base <= 0.05):.3f} (±0.004)\n"
        f"  Survey-Calibrated:   {np.mean(p_survey <= 0.05):.3f} (±0.004)",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_ext1a_h1_calibrated_null.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Figure Ext 1a to {out_path}")
    return out_path


def plot_figure_ext1b(dpi: int = 300) -> Path:
    """Plot directional contrast t-statistic null distribution for H2 as standalone figure."""
    shard_base = RESULTS_DIR / "ext_a1_h2_null_base_n183.parquet"
    shard_survey = RESULTS_DIR / "ext_a1_h2_null_survey_n183.parquet"

    df_base = pd.read_parquet(shard_base)
    df_survey = pd.read_parquet(shard_survey)

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=dpi)

    t_base = df_base["contrast_t"].values
    t_survey = df_survey["contrast_t"].values

    ax.hist(t_base, bins=50, density=True, alpha=0.45, color="#1f77b4", label="Base H2 Null DGP (n=183, R=5,000)")
    ax.hist(t_survey, bins=50, density=True, alpha=0.45, color="#d62728", label="Survey-Calibrated Null (n=183, R=5,000)")

    # Standard normal density benchmark
    x_grid = np.linspace(-4, 4, 300)
    ax.plot(x_grid, stats.norm.pdf(x_grid), "k--", lw=1.6, label="Standard Normal N(0, 1) Benchmark")

    # Mark survey observed contrast t = -2.3393
    t_obs = -2.3393
    p_cal_base = float(np.mean(np.abs(t_base) >= abs(t_obs)))
    p_cal_survey = float(np.mean(np.abs(t_survey) >= abs(t_obs)))

    ax.axvline(t_obs, color="purple", ls=":", lw=2.0, label=f"Observed Survey t = {t_obs:.3f}")
    ax.axvline(-1.96, color="grey", ls="-.", alpha=0.75, label="Critical t (alpha=0.05, two-sided)")
    ax.axvline(1.96, color="grey", ls="-.", alpha=0.75)

    ax.set_xlabel("Directional Contrast t-Statistic (B_i - B_ii)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Directional Contrast Null Distribution for H2 (n = 183, R = 5,000)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.95)

    ax.text(
        -3.8, 0.22,
        f"Empirical Contrast Values:\n"
        f"  Observed Diff: beta_Bi - beta_Bii = -0.2412\n"
        f"  HC3 Contrast SE: 0.1031 (t = -2.3393)\n"
        f"Calibrated Two-Sided p-Value:\n"
        f"  Base Null DGP:       p = {p_cal_base:.4f} (±0.0019)\n"
        f"  Survey-Calibrated:   p = {p_cal_survey:.4f} (±0.0019)\n"
        f"Type I Error Rate at alpha=0.05:\n"
        f"  Base: {float(df_base['h2_rejected'].mean()):.3f} | Survey: {float(df_survey['h2_rejected'].mean()):.3f}",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_ext1b_h2_contrast_null.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Figure Ext 1b to {out_path}")
    return out_path
    print(f"[+] Saved Figure Ext 1 to {out_path}")
    return out_path


def plot_figure_ext2(dpi: int = 300) -> Path:
    """Plot interaction screening FWER across N0-N5."""
    csv_path = TABLES_DIR / "table_ext_a2_interaction_nulls.csv"
    df = pd.read_csv(csv_path)

    # Focus on n=183 for primary comparison
    df_183 = df[df["Sample Size n"] == 183].copy()

    # Extract numerical rates
    df_183["m2b_num"] = df_183["M2b Holm FWER"].apply(lambda x: float(x.split()[0]))
    df_183["m2c_num"] = df_183["M2c FDR Rate"].apply(lambda x: float(x.split()[0]))
    df_183["m3_num"] = df_183["M3 Stability FWER"].apply(lambda x: float(x.split()[0]))

    labels = [
        "N0: Baseline",
        "N1: High Corr",
        "N2: Survey Corr",
        "N3: Heteroscedastic",
        "N4: Ceiling +0.6",
        "N5: Curv (psi=0.03)",
        "N5: Curv (psi=0.08)",
    ]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=dpi)

    x = np.arange(len(labels))
    width = 0.25

    rects1 = ax.bar(x - width, df_183["m2b_num"], width, label="M2b: OLS + Holm Correction", color="#2ca02c", alpha=0.85)
    rects2 = ax.bar(x, df_183["m2c_num"], width, label="M2c: OLS + Benjamini-Hochberg FDR", color="#8c564b", alpha=0.85)
    rects3 = ax.bar(x + width, df_183["m3_num"], width, label="M3: Elastic Net Stability Selection", color="#ff7f0e", alpha=0.85)

    ax.axhline(0.05, color="red", ls="--", lw=1.5, label="Nominal Error Bound (alpha = 0.05)")

    ax.set_ylabel("Empirical Family-Wise / False Discovery Rate")
    ax.set_title("Interaction Screening False Detection Rate Under Pure Nulls (psi = 0, n = 183, R = 1,000)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, max(0.20, df_183["m2c_num"].max() + 0.05))
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="upper left")

    # Add bar values
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            if height > 0.005:
                ax.annotate(
                    f"{height:.3f}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=8,
                )

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_ext2_interaction_null_screening.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Figure Ext 2 to {out_path}")
    return out_path


def plot_figure_ext3(dpi: int = 300) -> Path:
    """Plot M3 selection frequency profiles under N0 vs N5 curvature."""
    shard_n0 = RESULTS_DIR / "ext_a2_N0_baseline_n183.parquet"
    shard_n5 = RESULTS_DIR / "ext_a2_N5_curvature_psi08_n183.parquet"

    df_n0 = pd.read_parquet(shard_n0)
    df_n5 = pd.read_parquet(shard_n5)

    # Average selection frequency for each of the 15 candidate terms
    def get_avg_freqs(df_shard):
        first_row = df_shard.iloc[0]["m3_selection_frequencies_15"]
        term_names = list(first_row.keys())
        freq_mat = np.array([list(row.values()) for row in df_shard["m3_selection_frequencies_15"]])
        return term_names, np.mean(freq_mat, axis=0)

    terms, freqs_n0 = get_avg_freqs(df_n0)
    _, freqs_n5 = get_avg_freqs(df_n5)

    # Shorten term labels for clean visualization
    clean_labels = [
        t.replace("score_", "").replace("_x_", " × ")
        for t in terms
    ]

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=dpi)

    x = np.arange(len(terms))
    width = 0.35

    ax.bar(x - width/2, freqs_n0, width, label="N0 Baseline Null (psi = 0)", color="#1f77b4", alpha=0.85)
    ax.bar(x + width/2, freqs_n5, width, label="N5 Curvature Null (psi_q = 0.08, no interaction)", color="#d62728", alpha=0.85)

    ax.axhline(0.70, color="darkred", ls="--", lw=1.5, label="Stability Selection Cutoff (pi = 0.70)")
    ax.axvline(4.5, color="grey", ls=":", lw=1.2)
    ax.text(2.0, 0.85, "Linear Main Effects", ha="center", fontsize=10, fontweight="bold", alpha=0.7)
    ax.text(9.5, 0.85, "Pairwise Interaction Candidates (10 Terms)", ha="center", fontsize=10, fontweight="bold", alpha=0.7)

    ax.set_ylabel("Mean Bootstrap Selection Frequency (pi)")
    ax.set_title("M3 Selection Frequency Profiles Across All 15 Terms: Baseline vs Quadratic Curvature (n=183)")
    ax.set_xticks(x)
    ax.set_xticklabels(clean_labels, rotation=45, ha="right")
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="upper left")

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_ext3_stability_selection_profiles.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Figure Ext 3 to {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    plot_figure_ext1a(dpi=args.dpi)
    plot_figure_ext1b(dpi=args.dpi)
    plot_figure_ext2(dpi=args.dpi)
    plot_figure_ext3(dpi=args.dpi)
    print("All extension figures generated successfully!")
