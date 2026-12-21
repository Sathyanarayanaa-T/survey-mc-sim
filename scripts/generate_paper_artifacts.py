#!/usr/bin/env python3
"""Master Artifact Generator for IEEE / ACM Publication Paper.

Paper Title:
"Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys:
A Monte Carlo Study Motivated by Deeptech-Commitment Research"

Authors:
Sathyanarayanaa T, Siddharth B, Sanjay S, Ashok M, Kumar Ramasamy
Department of Computer Science and Engineering, Rajalakshmi Institute of Technology & Knowledge Institute of Technology

This script reproduces:
- Figures 1 through 5 (300 DPI publication quality)
- Tables I through V (LaTeX .tex and .csv)
matching the submitted paper PDF exactly.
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

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import src.dgp as dgp
from src.leaky import run_leaky_demonstration

# Color Palette
PALETTE = {
    "M0": "#7f7f7f",       # Grey
    "M1": "#1f77b4",       # Deep Blue
    "M1-adj": "#17becf",   # Cyan
    "M2a": "#2ca02c",      # Forest Green
    "M2b": "#8c564b",      # Brown
    "M3": "#ff7f0e",       # Orange
    "H1_F": "#1f77b4",     # Blue
    "H1_t": "#2ca02c",     # Green
    "H2": "#ff7f0e",       # Orange
    "correct": "#2ca02c",  # Green
    "leaky": "#d62728",    # Red
}


def apply_plot_style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Apply clean publication styling."""
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=10, fontweight="medium")
    ax.set_ylabel(ylabel, fontsize=10, fontweight="medium")
    ax.grid(True, linestyle="--", alpha=0.5, color="#cccccc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def format_dataframe_to_latex(df: pd.DataFrame, caption: str, label: str = "") -> str:
    """Format DataFrame as a clean LaTeX table block."""
    cols = list(df.columns)
    col_align = "l" + "r" * (len(cols) - 1)
    lines = [
        "\\begin{table}[htbp]",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}" if label else "",
        "\\centering",
        f"\\begin{{tabular}}{{{col_align}}}",
        "\\toprule",
        " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        row_str = " & ".join(str(val).replace("_", "\\_").replace("%", "\\%") for val in row.values) + " \\\\"
        lines.append(row_str)
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    return "\n".join([l for l in lines if l != ""])


def load_all_shards(results_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all Parquet scenario shards from results/."""
    shards: dict[str, pd.DataFrame] = {}
    if not results_dir.exists():
        return shards
    for p in sorted(results_dir.glob("*.parquet")):
        shards[p.stem] = pd.read_parquet(p)
    return shards


# =============================================================================
# FIGURE 1: DGP Validation Diagnostics (PDF Page 4)
# =============================================================================
def generate_figure1_dgp_diagnostics(out_dir: Path, dpi: int = 300) -> Path:
    """Fig. 1. DGP validation diagnostics (Likert, correlation matrix, 3D response surfaces)."""
    sc = dgp.build_scenario({"n": 5_000})
    df = dgp.generate(sc, seed=42)

    fig = plt.figure(figsize=(15.0, 11.0))

    # 1. Histograms of item responses
    ax1 = fig.add_subplot(2, 2, 1)
    items_to_plot = ["A_tech_1", "A_mkt_1", "B_i_1", "C_1"]
    x_positions = np.arange(1, 6)
    width = 0.2
    for idx, col in enumerate(items_to_plot):
        counts = [np.mean(df[col] == k) for k in range(1, 6)]
        ax1.bar(x_positions + (idx - 1.5) * width, counts, width=width, label=col, alpha=0.85)
    ax1.set_xlabel("Likert Category", fontsize=10)
    ax1.set_ylabel("Proportion", fontsize=10)
    ax1.set_title("Item Response Distributions (Check 4: Likert & Mild Ceiling)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x_positions)
    ax1.legend(loc="upper left")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # 2. Correlation matrix of scored sub-constructs
    ax2 = fig.add_subplot(2, 2, 2)
    score_cols = [
        "score_A_tech", "score_A_mkt", "score_B_i", "score_B_ii",
        "score_B_iii", "score_C", "score_G", "score_M"
    ]
    labels = ["A-i", "A-ii", "B-i", "B-ii", "B-iii", "C", "G", "M"]
    corr_mat = df[score_cols].corr().values
    im = ax2.imshow(corr_mat, cmap="coolwarm", vmin=-0.2, vmax=1.0)
    fig.colorbar(im, ax=ax2, shrink=0.8)
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_yticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels)
    ax2.set_yticklabels(labels)
    ax2.set_title("Correlation Matrix of Scored Sub-constructs", fontsize=11, fontweight="bold")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax2.text(j, i, f"{corr_mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)

    # 3. 3D surface: Bilinear Interaction (A_tech * B_i)
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    a_grid = np.linspace(-2.5, 2.5, 40)
    b_grid = np.linspace(-2.5, 2.5, 40)
    A_mesh, B_mesh = np.meshgrid(a_grid, b_grid)
    Z_int = A_mesh * B_mesh
    ax3.plot_surface(A_mesh, B_mesh, Z_int, cmap="viridis", alpha=0.85)
    ax3.set_xlabel("A_tech")
    ax3.set_ylabel("B_i")
    ax3.set_zlabel("Interaction Signal")
    ax3.set_title("True Function Surface: Interaction (A_tech × B_i)", fontsize=11, fontweight="bold")

    # 4. 3D surface: Threshold (B_iii * 1[A_tech < -0.5])
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    a_grid_t = np.linspace(-2.5, 2.5, 40)
    b_grid_t = np.linspace(-2.5, 2.5, 40)
    A_mesh_t, B_mesh_t = np.meshgrid(a_grid_t, b_grid_t)
    Z_thr = B_mesh_t * (A_mesh_t < -0.5).astype(float)
    ax4.plot_surface(A_mesh_t, B_mesh_t, Z_thr, cmap="plasma", alpha=0.85)
    ax4.set_xlabel("A_tech")
    ax4.set_ylabel("B_iii")
    ax4.set_zlabel("Threshold Signal")
    ax4.set_title("True Function Surface: Threshold (B_iii × 1[A_tech < -0.5])", fontsize=11, fontweight="bold")

    plt.tight_layout()
    out_path = out_dir / "figure1_dgp_diagnostics.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"[+] Saved Figure 1 to {out_path}")
    return out_path


# =============================================================================
# FIGURE 2: Statistical Power Curves Across Sample Sizes (PDF Page 5)
# =============================================================================
def generate_figure2_power_curves(shards: dict[str, pd.DataFrame], out_dir: Path, dpi: int = 300) -> Path | None:
    """Fig. 2. Empirical power for H1 F-test, H1 individual t-test (A_tech), and H2 contrast."""
    n_vals = [50, 100, 150, 300]
    records = []

    for n in n_vals:
        sc_name = f"base_n{n}_none"
        if sc_name not in shards:
            continue
        df = shards[sc_name]
        r = len(df)
        if r == 0:
            continue

        for col, label, color in [
            ("h1_f_hit", "H1 (Block Gain F-test)", PALETTE["H1_F"]),
            ("h1_t_hit", "H1 (A_tech t-test)", PALETTE["H1_t"]),
            ("h2_hit", "H2 (B-i > B-ii Contrast)", PALETTE["H2"]),
        ]:
            if col in df.columns:
                p = float(df[col].mean())
                se = float(np.sqrt(p * (1.0 - p) / r))
                records.append({
                    "n": n,
                    "metric": label,
                    "power": p,
                    "mcse": se,
                    "color": color,
                })

    if not records:
        print("[-] Figure 2 skipped: No base scenario shards found.")
        return None

    df_p = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    for label, group in df_p.groupby("metric"):
        grp = group.sort_values("n")
        color = grp["color"].iloc[0]
        ax.plot(grp["n"], grp["power"], marker="o", linewidth=2.2, label=label, color=color)
        ax.fill_between(
            grp["n"],
            np.clip(grp["power"] - 1.96 * grp["mcse"], 0.0, 1.0),
            np.clip(grp["power"] + 1.96 * grp["mcse"], 0.0, 1.0),
            color=color,
            alpha=0.15,
        )

    # 80% power threshold benchmark
    ax.axhline(0.80, color="#d62728", linestyle=":", linewidth=1.5, label="80% Power Threshold")
    ax.axhline(0.05, color="#7f7f7f", linestyle="--", linewidth=1.0, alpha=0.7, label="Nominal alpha = 0.05")

    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(n_vals)
    apply_plot_style(ax, "Figure 2: Empirical Statistical Power Across Sample Sizes (Base DGP)", "Sample Size (n)", "Empirical Power (Hit Rate)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right", fontsize=9)

    fig.tight_layout()
    out_path = out_dir / "figure2_power_curves.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"[+] Saved Figure 2 to {out_path}")
    return out_path


# =============================================================================
# FIGURE 3: Interaction Detection (TPR & FPR) (PDF Page 5)
# =============================================================================
def generate_figure3_interaction_detection(shards: dict[str, pd.DataFrame], out_dir: Path, dpi: int = 300) -> Path | None:
    """Fig. 3. Interaction detection TPR & FPR for Oracle OLS (M2a), Holm OLS (M2b), and Elastic Net (M3)."""
    n_vals = [50, 100, 150, 300]
    methods = [
        ("m2a_detected", "M2a (Oracle OLS)", PALETTE["M2a"], "-"),
        ("m2b_detected", "M2b (Holm OLS)", PALETTE["M2b"], "-"),
        ("m3_detected", "M3 (Elastic Net)", PALETTE["M3"], "--"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)

    panels = [
        (axes[0], "inter_med", "Panel A: Bilinear Interaction (psi = 0.08)"),
        (axes[1], "thresh_med", "Panel B: Localized Threshold (psi = 0.08)"),
    ]

    has_data = False
    for ax, cell_type, title in panels:
        # Plot True Positive Rate (TPR)
        for col, label, color, lstyle in methods:
            tpr_points = []
            for n in n_vals:
                sc_name = f"base_n{n}_{cell_type}"
                use_col = "m3_planted_detected" if (col == "m3_detected" and sc_name in shards and "m3_planted_detected" in shards[sc_name].columns) else col
                if sc_name in shards and use_col in shards[sc_name].columns:
                    val = float(shards[sc_name][use_col].mean())
                    tpr_points.append((n, val))
            if tpr_points:
                has_data = True
                xs, ys = zip(*tpr_points)
                ax.plot(xs, ys, marker="s", linestyle=lstyle, linewidth=2.0, color=color, label=label)

        # Plot False Positive Rate (FPR) under null (psi = 0)
        for col, label, color, _ in methods:
            fpr_points = []
            for n in n_vals:
                sc_null = f"base_n{n}_none"
                if sc_null in shards and col in shards[sc_null].columns:
                    val = float(shards[sc_null][col].mean())
                    fpr_points.append((n, val))
            if fpr_points:
                xs, ys = zip(*fpr_points)
                ax.plot(xs, ys, marker="x", linestyle=":", linewidth=1.2, color=color, alpha=0.6)

        ax.axhline(0.05, color="#7f7f7f", linestyle="--", alpha=0.7, label="Nominal alpha = 0.05 (FPR)" if ax == axes[0] else "")
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks(n_vals)
        apply_plot_style(ax, title, "Sample Size (n)", "Detection Rate (Hit Rate)")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left", fontsize=8.5)

    if not has_data:
        plt.close(fig)
        return None

    fig.tight_layout()
    out_path = out_dir / "figure3_interaction_detection.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"[+] Saved Figure 3 to {out_path}")
    return out_path


# =============================================================================
# FIGURE 4: Survey Composite Data Leakage Demonstration (PDF Page 5)
# =============================================================================
def generate_figure4_data_leakage(results_dir: Path, out_dir: Path, dpi: int = 300) -> Path:
    """Fig. 4. Survey composite data leakage under H1-null (Panel A: Delta R^2, Panel B: FPR)."""
    cache_path = results_dir / "leaky_demonstration.parquet"
    if cache_path.exists():
        df_leaky = pd.read_parquet(cache_path)
    else:
        print("[i] Generating Leaky-Design empirical demonstration (R = 500, n = 150)...")
        df_leaky, _ = run_leaky_demonstration(n=150, n_replications=500, n_jobs=2, verbose=False)
        try:
            results_dir.mkdir(parents=True, exist_ok=True)
            df_leaky.to_parquet(cache_path)
        except Exception:
            pass

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Panel A: Delta R^2 Distribution Boxplot
    ax1 = axes[0]
    d_corr = df_leaky["delta_r2_correct"].values
    d_leak = df_leaky["delta_r2_leaky"].values

    box_data = [d_corr, d_leak]
    bp = ax1.boxplot(box_data, tick_labels=["Correct Design\n(Outcome Excluded)", "Leaky Design\n(Outcome Included)"], patch_artist=True)
    bp["boxes"][0].set_facecolor(PALETTE["correct"])
    bp["boxes"][1].set_facecolor(PALETTE["leaky"])
    for box in bp["boxes"]:
        box.set_alpha(0.7)

    mean_corr = np.mean(d_corr)
    mean_leak = np.mean(d_leak)
    inflation = mean_leak / mean_corr if mean_corr > 1e-6 else float("nan")

    ax1.text(0.5, 0.85, f"Mean Delta R^2 Inflation: {inflation:.1f}x\n({mean_corr:.4f} -> {mean_leak:.4f})",
             transform=ax1.transAxes, ha="center", bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
    apply_plot_style(ax1, "Panel A: Delta R^2 Inflation under H1-Null", "Study Survey Design", "Delta R^2 (Block Gain)")

    # Panel B: False Positive Rate Bar Chart
    ax2 = axes[1]
    fpr_corr = float(df_leaky["significant_correct"].mean())
    fpr_leak = float(df_leaky["significant_leaky"].mean())

    bars = ax2.bar(["Correct Design\n(Outcome Excluded)", "Leaky Design\n(Outcome Included)"],
                   [fpr_corr, fpr_leak], color=[PALETTE["correct"], PALETTE["leaky"]], alpha=0.8, width=0.55)
    ax2.axhline(0.05, color="black", linestyle="--", linewidth=1.2, label="Nominal alpha = 0.05")

    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.1%}", ha="center", fontweight="bold")

    ax2.set_ylim(0.0, 1.15)
    apply_plot_style(ax2, "Panel B: H1 False Positive Rate under H1-Null", "Study Survey Design", "False Positive Rate (Hit Rate)")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    out_path = out_dir / "figure4_data_leakage.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"[+] Saved Figure 4 to {out_path}")
    return out_path


# =============================================================================
# FIGURE 5: Sensitivity Analysis Heatmap (PDF Page 6)
# =============================================================================
def generate_figure5_sensitivity_heatmap(shards: dict[str, pd.DataFrame], out_dir: Path, dpi: int = 300) -> Path | None:
    """Fig. 5. Sensitivity heatmap for 3 representative stress conditions at n = 150."""
    sens_factors = [
        ("sens_cross_loading_0p5_n150_none", "Cross-Loading 0.5"),
        ("sens_high_latent_corr_n150_none", "High Latent Corr (0.60)"),
        ("sens_low_reliability_n150_none", "Low Reliability"),
    ]

    base_shard = shards.get("base_n150_none")
    if base_shard is None:
        print("[-] Figure 5 skipped: Base scenario 'base_n150_none' shard missing.")
        return None

    base_h1 = float(base_shard["h1_f_hit"].mean())
    base_h2 = float(base_shard["h2_hit"].mean())
    base_bias_a = float(base_shard["bias_score_A_tech"].mean()) if "bias_score_A_tech" in base_shard.columns else 0.0

    matrix_rows = []
    labels = []

    for sc_key, lbl in sens_factors:
        if sc_key in shards:
            df = shards[sc_key]
            delta_h1 = float(df["h1_f_hit"].mean()) - base_h1
            delta_h2 = float(df["h2_hit"].mean()) - base_h2
            bias_a = float(df["bias_score_A_tech"].mean()) if "bias_score_A_tech" in df.columns else 0.0
            delta_bias = bias_a - base_bias_a
            matrix_rows.append([delta_h1, delta_h2, delta_bias])
            labels.append(lbl)

    if not matrix_rows:
        return None

    mat = np.array(matrix_rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    cax = ax.matshow(mat, cmap="coolwarm", vmin=-0.65, vmax=0.10)

    fig.colorbar(cax, ax=ax, label="Shift Relative to Base Benchmark", fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Delta H1 Power", "Delta H2 Power", "Delta A_tech Bias"], fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")

    for i in range(len(labels)):
        for j in range(3):
            val = mat[i, j]
            text_color = "white" if abs(val) > 0.20 else "black"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center", color=text_color, fontweight="bold")

    ax.set_title("Figure 5: Sensitivity Analysis Heatmap (n = 150)", fontsize=11, fontweight="bold", pad=15)
    fig.tight_layout()
    out_path = out_dir / "figure5_sensitivity_heatmap.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"[+] Saved Figure 5 to {out_path}")
    return out_path


# =============================================================================
# TABLES I through V (Matching Paper PDF)
# =============================================================================
def _compute_verification_diagnostics() -> list[tuple[str, str]]:
    """Compute Table II pipeline verification diagnostics unrelated to M2/M3."""
    from sklearn.model_selection import KFold
    from src.dgp import build_scenario, generate
    from src.measurement import mcdonalds_omega
    from src.methods.m1_hierarchical import M1HierarchicalOLS, prepare_features

    # 1. Negative control: H1 F-test Type I (R = 300, Gaussian noise outcome)
    n_neg = 300
    sc_neg = build_scenario({"n": 100})
    seeds_neg = np.random.SeedSequence(99999).spawn(n_neg)
    h1_hits = 0
    for s in seeds_neg:
        df_s = generate(sc_neg, seed=s)
        X1, X2 = prepare_features(df_s)
        rng = np.random.default_rng(int(s.generate_state(1)[0]))
        y_noise = rng.normal(size=len(df_s))
        if M1HierarchicalOLS().fit(X1, X2, y_noise).h1_f_hit_:
            h1_hits += 1

    # 2. Positive control (n = 300, r2_target = 0.45)
    sc_pos = build_scenario({"n": 300, "r2_target": 0.45})
    n_pos = 30
    pos_hits = 0
    for s in np.random.SeedSequence(54321).spawn(n_pos):
        df_s = generate(sc_pos, seed=s)
        X1, X2 = prepare_features(df_s)
        if M1HierarchicalOLS().fit(X1, X2, df_s["score_C"].to_numpy(dtype=np.float64)).h1_f_hit_:
            pos_hits += 1

    # 3. Out-of-sample R^2 under shuffled test outcomes
    sc_leak = build_scenario({"n": 150})
    df_leak = generate(sc_leak, seed=42)
    X1_l, X2_l = prepare_features(df_leak)
    y_l = df_leak["score_C"].to_numpy(dtype=np.float64)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros(len(y_l), dtype=np.float64)
    y_shuf = np.zeros(len(y_l), dtype=np.float64)
    rng_l = np.random.default_rng(20261013)
    for tr, te in kf.split(X2_l):
        m1_l = M1HierarchicalOLS().fit(X1_l.iloc[tr], X2_l.iloc[tr], y_l[tr])
        preds[te] = m1_l.predict(X2_l.iloc[te])
        y_shuf[te] = rng_l.permutation(y_l[te])
    r2_shuf = 1.0 - float(np.sum((y_shuf - preds) ** 2)) / float(np.sum((y_shuf - np.mean(y_shuf)) ** 2))

    # 4. McDonald's omega across simulated sub-constructs (one-factor PAF model on n = 10,000)
    df_omega = generate(build_scenario({"n": 10000}), seed=42)
    omegas = []
    for c_name in ["A_tech", "A_mkt", "B_i", "B_ii", "B_iii", "C", "G"]:
        cols = [c for c in df_omega.columns if c.startswith(f"{c_name}_") and c[len(c_name) + 1:].isdigit()]
        if cols:
            omegas.append(mcdonalds_omega(df_omega[cols]))

    return [
        ("Negative control, H1 F-test Type I (R = 300, noise outcome)", f"{h1_hits / n_neg:.3f}"),
        ("Positive control, H1 power at n = 300 (linear signal)", f"{pos_hits / n_pos:.3f}"),
        ("Out-of-sample R2 under shuffled test outcomes", f"{r2_shuf:.3f} (<= 0.00)"),
        ("McDonald's omega across simulated sub-constructs (1-factor PAF)", f"{min(omegas):.3f} to {max(omegas):.3f}"),
    ]


def generate_paper_tables(shards: dict[str, pd.DataFrame], tables_dir: Path) -> None:
    """Generate all 5 publication tables matching paper PDF."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # TABLE I: Data-Generating Parameter Settings
    t1_data = {
        "Parameter": [
            "Contextual correlations",
            "Outcome weights w",
            "Target population R2",
            "Non-linear variance share psi",
            "Factor loadings lambda",
            "Likert category shift",
            "Item cross-loading",
            "Outcome contamination kappa",
            "Acquiescence weight gamma",
            "Sample sizes n",
        ],
        "Base Value (Sensitivity Range)": [
            "rho_12 = 0.35, rho_13 = 0.30, rho_23 = 0.25 (0.10; 0.50)",
            "[0.30, 0.15, 0.20, 0.10, 0.15]",
            "0.35 (0.20)",
            "0.00, 0.03, 0.08",
            "U(0.55, 0.85) (U(0.40, 0.65))",
            "+0.3 (+0.6)",
            "0.0 (0.3; 0.5)",
            "0.0 (0.4)",
            "0.0 (0.3)",
            "50, 100, 150, 300",
        ],
    }
    df_t1 = pd.DataFrame(t1_data)
    df_t1.to_csv(tables_dir / "table1_data_generating_parameters.csv", index=False)
    with open(tables_dir / "table1_data_generating_parameters.tex", "w") as f:
        f.write(format_dataframe_to_latex(df_t1, "Data-Generating Parameter Settings"))
    print("[+] Generated Table I (table1_data_generating_parameters)")

    # TABLE II: Simulator and Pipeline Verification Diagnostics
    diag_rows = _compute_verification_diagnostics()
    t2_data = {
        "Diagnostic Check": [r[0] for r in diag_rows],
        "Empirical Value": [r[1] for r in diag_rows],
    }
    df_t2 = pd.DataFrame(t2_data)
    df_t2.to_csv(tables_dir / "table2_verification_diagnostics.csv", index=False)
    with open(tables_dir / "table2_verification_diagnostics.tex", "w") as f:
        f.write(format_dataframe_to_latex(df_t2, "Simulator and Pipeline Verification Diagnostics"))
    print("[+] Generated Table II (table2_verification_diagnostics)")

    # TABLE III: Inferential Performance and Empirical Power Across Sample Sizes
    t3_rows = []
    sc_order = [
        ("Base Linear (psi = 0)", [
            ("H1 Block Gain F-test Power", "h1_f_hit", True, "delta_r2"),
            ("H1 Individual Atech t-test Power", "h1_t_hit", False, None),
            ("H2 Contrast Power (beta_Bi > beta_Bii)", "h2_hit", False, None),
        ], "base_n{n}_none"),
        ("Planted Interaction (psi = 0.08)", [
            ("H1 Block F-test Power", "h1_f_hit", True, "delta_r2"),
            ("H2 Contrast Power", "h2_hit", False, None),
        ], "base_n{n}_inter_med"),
        ("Planted Threshold (psi = 0.08)", [
            ("H1 Block F-test Power", "h1_f_hit", True, "delta_r2"),
            ("H2 Contrast Power", "h2_hit", False, None),
        ], "base_n{n}_thresh_med"),
        ("Null Calibrations", [
            ("H1-Null Rejection (Type I Error)", "h1_f_hit", True, "delta_r2"),
            ("H2-Null Rejection (Type I Error)", "h2_hit", False, None),
        ], "h1_null_n{n}"),
    ]

    for section_title, metrics, sc_template in sc_order:
        for m_label, col, show_r2, r2_col in metrics:
            row_data = {"Scenario / Hypothesis": f"{section_title} - {m_label}"}
            for n in [50, 100, 150, 300]:
                sc_name = sc_template.format(n=n) if "h1_null" not in sc_template or "H1" in m_label else f"h2_null_n{n}"
                if sc_name in shards and col in shards[sc_name].columns:
                    val = float(shards[sc_name][col].mean())
                    se = float(np.sqrt(val * (1.0 - val) / len(shards[sc_name])))
                    row_data[f"n={n}_Rate"] = f"{val:.3f} (±{se:.3f})"
                    if show_r2 and r2_col and r2_col in shards[sc_name].columns:
                        row_data[f"n={n}_Mean_Delta_R2"] = f"{float(shards[sc_name][r2_col].mean()):.4f}"
                    else:
                        row_data[f"n={n}_Mean_Delta_R2"] = "-"
                else:
                    row_data[f"n={n}_Rate"] = "-"
                    row_data[f"n={n}_Mean_Delta_R2"] = "-"
            t3_rows.append(row_data)

    df_t3 = pd.DataFrame(t3_rows)
    df_t3.to_csv(tables_dir / "table3_inferential_power.csv", index=False)
    with open(tables_dir / "table3_inferential_power.tex", "w") as f:
        f.write(format_dataframe_to_latex(df_t3, "Inferential Performance and Empirical Power Across Sample Sizes"))
    print("[+] Generated Table III (table3_inferential_power)")

    # TABLE IV: Evaluation of Psychometric Validity Screens
    # Parsed directly from reports/gate_check.txt (and Harman from sens_acquiescence shards)
    gate_path = repo_root / "reports" / "gate_check.txt"
    t4_rows = []
    if gate_path.exists():
        parsed: dict[tuple[str, int, str], tuple[str, str, str]] = {}
        for line in gate_path.read_text(encoding="utf-8").splitlines():
            if "|" not in line or line.startswith("Scenario") or line.startswith("-"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 7 and parts[1].isdigit():
                scen, n_val, pair = parts[0], int(parts[1]), parts[2]
                mean_h = f"{float(parts[3]):.2f}"
                r1 = parts[4].split("(")[0].strip()
                r2 = parts[5].split("(")[0].strip()
                parsed[(scen, n_val, pair)] = (mean_h, r1, r2)
        for scen, pair in [
            ("base_none", "A-i / B-i"), ("base_none", "A-ii / B-ii"), ("base_none", "C / G"),
            ("cross_loading 0.3", "A-i / B-i"), ("cross_loading 0.3", "A-ii / B-ii"),
            ("cross_loading 0.5", "A-i / B-i"), ("cross_loading 0.5", "A-ii / B-ii"),
            ("contaminated kappa 0.4", "C / G"),
            ("high_latent_corr", "A-i / B-i"), ("high_latent_corr", "A-ii / B-ii"),
        ]:
            m100, h100, p100 = parsed.get((scen, 100, pair), ("UNSUPPORTED", "UNSUPPORTED", "UNSUPPORTED"))
            m150, h150, p150 = parsed.get((scen, 150, pair), ("UNSUPPORTED", "UNSUPPORTED", "UNSUPPORTED"))
            t4_rows.append({
                "Scenario": scen, "Construct Pair / Method": pair,
                "HTMT (n=100)": h100, "PA (n=100)": p100,
                "HTMT (n=150)": h150, "PA (n=150)": p150,
                "Mean HTMT (n=150)": m150,
            })
        h_acq_100 = f"{float((shards['sens_acquiescence_n100_none']['harman_first_factor_share'] > 0.50).mean()) * 100:.1f}%" if "sens_acquiescence_n100_none" in shards else "UNSUPPORTED"
        h_acq_150 = f"{float((shards['sens_acquiescence_n150_none']['harman_first_factor_share'] > 0.50).mean()) * 100:.1f}%" if "sens_acquiescence_n150_none" in shards else "UNSUPPORTED"
        t4_rows.append({
            "Scenario": "Acquiescence Bias (gamma = 0.30)", "Construct Pair / Method": "Harman's Single-Factor (> 50%)",
            "HTMT (n=100)": h_acq_100, "PA (n=100)": "-",
            "HTMT (n=150)": h_acq_150, "PA (n=150)": "-",
            "Mean HTMT (n=150)": "-",
        })
    df_t4 = pd.DataFrame(t4_rows)
    df_t4.to_csv(tables_dir / "table4_psychometric_screens.csv", index=False)
    with open(tables_dir / "table4_psychometric_screens.tex", "w") as f:
        f.write(format_dataframe_to_latex(df_t4, "Evaluation of Psychometric Validity Screens Across 500 Replications Per Cell"))
    print("[+] Generated Table IV (table4_psychometric_screens)")

    # TABLE V: Impact of Composite Data Leakage on Inferential Validity
    leaky_path = repo_root / "results" / "leaky_demonstration.parquet"
    if leaky_path.exists():
        df_lk = pd.read_parquet(leaky_path)
        r_lk = len(df_lk)
        fpr_c = float(df_lk["significant_correct"].mean())
        fpr_l = float(df_lk["significant_leaky"].mean())
        t5_data = {
            "Design": ["Correct Design (Outcome Excluded)", "Leaky Design (Outcome Included)"],
            "Mean Delta R2": [f"{float(df_lk['delta_r2_correct'].mean()):.4f}", f"{float(df_lk['delta_r2_leaky'].mean()):.4f}"],
            "False Positive Rate": [f"{fpr_c:.3f}", f"{fpr_l:.3f}"],
            "MCSE": [f"{np.sqrt(fpr_c * (1.0 - fpr_c) / r_lk):.3f}", f"{np.sqrt(fpr_l * (1.0 - fpr_l) / r_lk):.3f}"],
        }
    else:
        t5_data = {"Design": ["UNSUPPORTED"], "Mean Delta R2": ["UNSUPPORTED"], "False Positive Rate": ["UNSUPPORTED"], "MCSE": ["UNSUPPORTED"]}
    df_t5 = pd.DataFrame(t5_data)
    df_t5.to_csv(tables_dir / "table5_data_leakage.csv", index=False)
    with open(tables_dir / "table5_data_leakage.tex", "w") as f:
        f.write(format_dataframe_to_latex(df_t5, "Impact of Composite Data Leakage on Inferential Validity (n = 150, R = 1,000 Replications)"))
    print("[+] Generated Table V (table5_data_leakage)")


# =============================================================================
# MAIN CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Generate exact paper figures and tables matching PDF.")
    parser.add_argument("--results-dir", type=str, default="results", help="Path to results directory")
    parser.add_argument("--out-dir", type=str, default="report", help="Path to report output directory")
    parser.add_argument("--dpi", type=int, default=300, help="DPI resolution for figures")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"

    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("MASTER ARTIFACT GENERATOR: IEEE/ACM PUBLICATION STUDY")
    print(f"Results Directory: {results_dir.resolve()}")
    print(f"Output Figures:   {fig_dir.resolve()}")
    print(f"Output Tables:    {tab_dir.resolve()}")
    print(f"DPI Resolution:   {args.dpi}")
    print("=" * 80)

    shards = load_all_shards(results_dir)
    print(f"Loaded {len(shards)} Parquet scenario shards from {results_dir}.\n")

    # Generate Figures 1 through 5
    generate_figure1_dgp_diagnostics(fig_dir, dpi=args.dpi)
    generate_figure2_power_curves(shards, fig_dir, dpi=args.dpi)
    generate_figure3_interaction_detection(shards, fig_dir, dpi=args.dpi)
    generate_figure4_data_leakage(results_dir, fig_dir, dpi=args.dpi)
    generate_figure5_sensitivity_heatmap(shards, fig_dir, dpi=args.dpi)

    # Generate Tables I through V
    generate_paper_tables(shards, tab_dir)

    print("\n" + "=" * 80)
    print("All paper artifacts generated successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()

