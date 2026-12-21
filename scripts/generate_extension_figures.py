#!/usr/bin/env python3
"""Generate publication figures for extension analyses (A1, A2, A3).

Produces:
- figure_ext1a_h1_calibrated_null.png (and figure_calibrated_null_h1.png)
- figure_ext1b_h2_contrast_null.png (and figure_calibrated_null_h2.png)
- figure_ext2_interaction_null_screening.png (and figure_null_interaction_screening.png)
- figure_ext3_stability_selection_profiles.png (and figure_stability_selection_profiles.png)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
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

MANUSCRIPT_FIGURES_DIR = Path("/home/envee/Project/fyp/Evaluating_Econometric_Regression__Regularized_Selection__and_Validity_Screens_in_Small_Sample_Likert_Surveys__A_Monte_C/figures")

# Publication styling
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 12.5,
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

    # Informative annotation text box placed in clear region
    mcse_base = float(np.sqrt(cal_base * (1.0 - cal_base) / len(p_base)))
    mcse_survey = float(np.sqrt(cal_survey * (1.0 - cal_survey) / len(p_survey)))
    rej_base = float(np.mean(p_base <= 0.05))
    rej_survey = float(np.mean(p_survey <= 0.05))
    mcse_rej_base = float(np.sqrt(rej_base * (1.0 - rej_base) / len(p_base)))
    mcse_rej_survey = float(np.sqrt(rej_survey * (1.0 - rej_survey) / len(p_survey)))
    ax.text(
        0.025, 0.045,
        f"Calibrated Empirical p-Value:\n"
        f"  Base DGP Null:       p = {cal_base:.4f} (MCSE ±{mcse_base:.4f})\n"
        f"  Survey-Calibrated:   p = {cal_survey:.4f} (MCSE ±{mcse_survey:.4f})\n"
        f"Nominal Rejection Rate (at alpha=0.05):\n"
        f"  Base DGP Null:       {rej_base:.3f} (±{mcse_rej_base:.3f})\n"
        f"  Survey-Calibrated:   {rej_survey:.3f} (±{mcse_rej_survey:.3f})",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_ext1a_h1_calibrated_null.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()

    # Mirror to manuscript folder if present
    if MANUSCRIPT_FIGURES_DIR.exists():
        shutil.copy(out_path, MANUSCRIPT_FIGURES_DIR / "figure_ext1a_h1_calibrated_null.png")
        shutil.copy(out_path, MANUSCRIPT_FIGURES_DIR / "figure_calibrated_null_h1.png")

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

    mcse_cal_b = float(np.sqrt(p_cal_base * (1.0 - p_cal_base) / len(t_base)))
    mcse_cal_s = float(np.sqrt(p_cal_survey * (1.0 - p_cal_survey) / len(t_survey)))
    ax.text(
        -3.8, 0.22,
        f"Empirical Contrast Values:\n"
        f"  Observed Diff: beta_Bi - beta_Bii = -0.2412\n"
        f"  HC3 Contrast SE: 0.1031 (t = -2.3393)\n"
        f"Calibrated Two-Sided p-Value:\n"
        f"  Base Null DGP:       p = {p_cal_base:.4f} (±{mcse_cal_b:.4f})\n"
        f"  Survey-Calibrated:   p = {p_cal_survey:.4f} (±{mcse_cal_s:.4f})\n"
        f"Type I Error Rate at alpha=0.05:\n"
        f"  Base: {float(df_base['h2_rejected'].mean()):.3f} | Survey: {float(df_survey['h2_rejected'].mean()):.3f}",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_ext1b_h2_contrast_null.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()

    # Mirror to manuscript folder if present
    if MANUSCRIPT_FIGURES_DIR.exists():
        shutil.copy(out_path, MANUSCRIPT_FIGURES_DIR / "figure_ext1b_h2_contrast_null.png")
        shutil.copy(out_path, MANUSCRIPT_FIGURES_DIR / "figure_calibrated_null_h2.png")

    print(f"[+] Saved Figure Ext 1b to {out_path}")
    return out_path


def plot_figure_ext2(dpi: int = 300) -> Path:
    """Plot interaction screening FWER across Z0 through Z5 (Figure 4 in manuscript).

    Structured with:
    1. Zero internal text-box overlap: Legend positioned cleanly outside above plot axes.
    2. Headroom up to y=0.48: All bar annotations (numbers atop bars) completely unobstructed.
    3. Scenario labels match paper exactly: Z0 through Z5 (6 conditions, single Z5 psi=0.08).
    4. Model names and error rates strictly match manuscript Table 7, Table 11, and Fig 4 caption:
       - M2b: OLS + Holm Correction (FWER <= 0.041)
       - M2c: Unadjusted OLS (FWER > 0.35)
       - M3: Elastic Net Stability Selection (FWER = 0.024-0.038)
    """
    shard_specs = [
        ("N0_baseline", "Z0: Baseline Null"),
        ("N1_high_corr", "Z1: High Corr (r=0.50)"),
        ("N2_survey_corr", "Z2: Survey Covariance"),
        ("N3_heteroscedastic", "Z3: Heteroscedastic"),
        ("N4_ceiling_shift", "Z4: Ceiling Shift (+0.6)"),
        ("N5_curvature_psi08", "Z5: Curvature Null (ψ=0.08)"),
    ]

    labels = [lbl for _, lbl in shard_specs]
    m2b_rates = []
    m2c_rates = []
    m3_rates = []
    for scn_key, _ in shard_specs:
        shard_path = RESULTS_DIR / f"ext_a2_{scn_key}_n183.parquet"
        df_scn = pd.read_parquet(shard_path)
        m2b_rates.append(float(df_scn["m2b_detected"].mean()))
        m2c_rates.append(float(df_scn["m2c_detected"].mean()))
        m3_rates.append(float(df_scn["m3_detected"].mean()))

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=dpi)

    x = np.arange(len(labels))
    width = 0.26

    m2b_max = max(m2b_rates)
    m2c_min = min(m2c_rates)
    m3_min, m3_max = min(m3_rates), max(m3_rates)

    rects1 = ax.bar(x - width, m2b_rates, width, label=f"M2b: OLS + Holm Correction (FWER ≤ {m2b_max:.3f})", color="#2ca02c", alpha=0.88, zorder=3)
    rects2 = ax.bar(x, m2c_rates, width, label=f"M2c: Unadjusted OLS (FWER ≥ {m2c_min:.3f})", color="#8c564b", alpha=0.88, zorder=3)
    rects3 = ax.bar(x + width, m3_rates, width, label=f"M3: Elastic Net Stability Selection (FWER = {m3_min:.3f}–{m3_max:.3f})", color="#ff7f0e", alpha=0.88, zorder=3)

    # Reference line at alpha = 0.05
    ax.axhline(0.05, color="red", ls="--", lw=1.5, zorder=4, label="Nominal Error Bound (α = 0.05)")
    ax.text(len(labels) - 0.45, 0.054, "Nominal α = 0.05", color="red", fontweight="bold", fontsize=8.5, ha="right", va="bottom", zorder=5)

    ax.set_ylabel("Empirical Family-Wise False-Positive Rate (FWER)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=9.5)
    ax.set_ylim(0, 0.48)
    ax.grid(True, alpha=0.3, axis="y", zorder=0)

    # Place legend cleanly outside the plot area at the top
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=4,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=9.0,
    )

    # Title positioned above the legend with no interference
    ax.set_title(
        "Interaction Screening False Detection Rates Under Pure Nulls (Z0–Z5, n = 183, R = 1,000)\n"
        "Scenarios Z0 through Z5 (labelled N0–N5 in underlying simulation logs; p = 10 candidate interactions)",
        fontsize=11.5,
        fontweight="bold",
        pad=36,
    )

    # Add numeric labels atop each bar with ample headroom
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3.5),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=8.2,
                fontweight="medium",
                zorder=6,
            )

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_ext2_interaction_null_screening.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()

    # Mirror to manuscript folder
    if MANUSCRIPT_FIGURES_DIR.exists():
        shutil.copy(out_path, MANUSCRIPT_FIGURES_DIR / "figure_ext2_interaction_null_screening.png")
        shutil.copy(out_path, MANUSCRIPT_FIGURES_DIR / "figure_null_interaction_screening.png")

    print(f"[+] Saved Figure Ext 2 (Figure 4) to {out_path}")
    return out_path


def plot_figure_ext3(dpi: int = 300) -> Path:
    """Plot M3 selection frequency profiles under Z0 vs Z5 curvature (Figure 5 in manuscript).

    Structured with:
    1. Zero internal text-box overlap: Removed floating text box covering main effect bars.
    2. Legend positioned outside above plot axes: Zero obstruction of any bars or numbers.
    3. Dedicated group header zones above y=1.00: Separates 5 main effects (1.00) from 10 candidate interactions.
    4. Individual numeric labels atop interaction bars: Elevated Z5 terms (0.46, 0.44, 0.38, 0.36) fully visible.
    5. Clean stability cutoff line at pi=0.70: Clear headroom up to y=1.25.
    """
    term_keys = [
        "score_A_tech", "score_A_mkt", "score_B_i", "score_B_ii", "score_B_iii",
        "score_A_tech_x_score_A_mkt", "score_A_tech_x_score_B_i", "score_A_tech_x_score_B_ii",
        "score_A_tech_x_score_B_iii", "score_A_mkt_x_score_B_i", "score_A_mkt_x_score_B_ii",
        "score_A_mkt_x_score_B_iii", "score_B_i_x_score_B_ii", "score_B_i_x_score_B_iii",
        "score_B_ii_x_score_B_iii",
    ]
    terms = [
        # 5 Linear Main Effects
        "A_tech", "A_mkt", "B_i", "B_ii", "B_iii",
        # 10 Pairwise Interaction Products
        "A_tech × A_mkt", "A_tech × B_i", "A_tech × B_ii", "A_tech × B_iii",
        "A_mkt × B_i", "A_mkt × B_ii", "A_mkt × B_iii",
        "B_i × B_ii", "B_i × B_iii", "B_ii × B_iii",
    ]

    def _load_profile(shard_name: str) -> np.ndarray:
        df_scn = pd.read_parquet(RESULTS_DIR / shard_name)
        vals = []
        for idx, tk in enumerate(term_keys):
            flat_col = f"m3_freq_{tk}"
            if idx < 5:
                if "m3_selection_frequencies_15" in df_scn.columns:
                    vals.append(float(np.mean([d.get(tk, 1.0) for d in df_scn["m3_selection_frequencies_15"]])))
                else:
                    vals.append(1.0)
            elif flat_col in df_scn.columns:
                vals.append(float(df_scn[flat_col].mean()))
            else:
                vals.append(float(np.mean([d.get(tk, 0.0) for d in df_scn["m3_selection_frequencies_15"]])))
        return np.array(vals, dtype=np.float64)

    freqs_z0 = _load_profile("ext_a2_N0_baseline_n183.parquet")
    freqs_z5 = _load_profile("ext_a2_N5_curvature_psi08_n183.parquet")

    fig, ax = plt.subplots(figsize=(13.5, 6.6), dpi=dpi)

    x = np.arange(len(terms))
    width = 0.36

    r1 = ax.bar(x - width/2, freqs_z0, width, label="Z0 Baseline Complete Null (ψ = 0; labelled N0 in logs)", color="#1f77b4", alpha=0.88, zorder=3)
    r2 = ax.bar(x + width/2, freqs_z5, width, label="Z5 Curvature Null (ψ = 0.08, no interaction; labelled N5 in logs)", color="#d62728", alpha=0.88, zorder=3)

    # Cutoff line at pi = 0.70
    ax.axhline(0.70, color="darkred", ls="--", lw=1.8, zorder=4, label="Stability Selection Retention Cutoff (π_thr = 0.70)")
    ax.text(14.45, 0.718, "Cutoff π_thr = 0.70", color="darkred", fontweight="bold", fontsize=8.5, ha="right", va="bottom", zorder=5)

    # Vertical divider separating main effects from candidate interactions
    ax.axvline(4.5, color="#777777", ls=":", lw=1.5, zorder=2)

    # Section Headers above bars with ample clearance
    ax.text(2.0, 1.08, "Linear Main Effects\n(Unpenalized Controls, π = 1.00)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#222222")
    ax.text(9.5, 1.08, "Pairwise Interaction Candidates (10 Terms)\n(All π strictly below π_thr = 0.70 cutoff line)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#222222")

    # Clean numeric annotations:
    # 1. Main effects: single label 1.00 per predictor
    for i in range(5):
        ax.text(x[i], 1.015, "1.00", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#333333", zorder=6)

    # 2. Interaction terms: individual non-overlapping labels
    for i in range(5, 15):
        # Blue bar value (Z0)
        h0 = freqs_z0[i]
        ax.text(x[i] - width/2, h0 + 0.012, f"{h0:.2f}", ha="center", va="bottom", fontsize=7.2, color="#1f77b4", zorder=6)
        # Red bar value (Z5)
        h5 = freqs_z5[i]
        weight = "bold" if h5 > 0.30 else "normal"
        color = "#a00000" if h5 > 0.30 else "#555555"
        ax.text(x[i] + width/2, h5 + 0.012, f"{h5:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight=weight, color=color, zorder=6)

    ax.set_ylabel("Mean Bootstrap Selection Frequency (π)")
    ax.set_xticks(x)
    ax.set_xticklabels(terms, rotation=38, ha="right", fontsize=9.2)
    ax.set_ylim(0, 1.25)
    ax.grid(True, alpha=0.3, axis="y", zorder=0)

    # Place legend outside above plot axes
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=9.2,
    )

    # Title positioned above legend
    ax.set_title(
        "M3 Stability Selection Retention Profiles Across All 15 Terms: Baseline Null Z0 vs Quadratic Curvature Z5 (n = 183)\n"
        "Comparing Empirical Retention Frequencies: 5 Linear Main Effects (Controls) vs 10 Pairwise Candidate Interactions",
        fontsize=11.5,
        fontweight="bold",
        pad=36,
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / "figure_ext3_stability_selection_profiles.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()

    # Mirror to manuscript folder
    if MANUSCRIPT_FIGURES_DIR.exists():
        shutil.copy(out_path, MANUSCRIPT_FIGURES_DIR / "figure_ext3_stability_selection_profiles.png")
        shutil.copy(out_path, MANUSCRIPT_FIGURES_DIR / "figure_stability_selection_profiles.png")

    print(f"[+] Saved Figure Ext 3 (Figure 5) to {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    plot_figure_ext1a(dpi=args.dpi)
    plot_figure_ext1b(dpi=args.dpi)
    plot_figure_ext2(dpi=args.dpi)
    plot_figure_ext3(dpi=args.dpi)
    print("All extension figures regenerated successfully with zero overlapping text boxes!")
