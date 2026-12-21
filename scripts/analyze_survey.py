#!/usr/bin/env python3
"""Empirical Survey Analysis Pipeline (Section 3.5 & Section 4.2).

Runs the full survey analysis pipeline on a de-identified survey CSV (defaulting
to data/synthetic_mock_survey.csv):
1. Reverse-keying and composite scoring (zero leakage by construction)
2. Measurement checks: Cronbach's alpha, McDonald's omega, scale correlations,
   marker-variable check, Harman's single-factor share, Horn's parallel analysis,
   corrected item-rest correlations, and HTMT
3. Pre-specified hierarchical OLS regression (M1, HC3) for H1 and H2 contrast
4. Exploratory Elastic Net stability selection (M3) over all 10 pairwise products
5. Post hoc robustness checks: affiliation/department ICC, demographic covariates,
   design-effect (DEFF) sensitivity table, and overlapping-item omission
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.measurement import (
    harman_first_factor_share,
    htmt,
    parallel_analysis,
)
from src.methods.m1_hierarchical import M1HierarchicalOLS
from src.methods.m3_elasticnet import M3ElasticNet


def cronbachs_alpha(items_df: pd.DataFrame) -> float:
    """Compute Cronbach's alpha on a DataFrame of scale items."""
    X = items_df.to_numpy(dtype=np.float64)
    k = X.shape[1]
    if k < 2:
        return float("nan")
    item_vars = np.var(X, axis=0, ddof=1)
    total_var = np.var(np.sum(X, axis=1), ddof=1)
    if total_var <= 1e-12:
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - np.sum(item_vars) / total_var))


def mcdonalds_omega(items_df: pd.DataFrame) -> float:
    """Compute McDonald's omega_total via single-factor loadings on standardized items."""
    X = items_df.to_numpy(dtype=np.float64)
    corr = np.corrcoef(X, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(corr)
    idx = int(np.argmax(eigvals))
    lam1 = eigvecs[:, idx] * np.sqrt(max(0.0, eigvals[idx]))
    if np.sum(lam1) < 0:
        lam1 = -lam1
    # Clamp loadings to [0, 0.99] and compute omega = (sum lam)^2 / ((sum lam)^2 + sum(1 - lam^2))
    lam = np.clip(lam1, -0.99, 0.99)
    sum_lam_sq = float(np.sum(lam) ** 2)
    sum_err = float(np.sum(1.0 - lam**2))
    return float(sum_lam_sq / max(1e-12, sum_lam_sq + sum_err))

# Mapping from canonical construct name to (item_prefix, n_items, reverse_1based_indices)
SCALE_DEFS = {
    "Bi": ("Bi", 5, [5]),
    "Bii": ("Bii", 4, [4]),
    "Biii": ("Biii", 6, [6]),
    "Atech": ("Atech", 5, [5]),
    "Amkt": ("Amkt", 4, [4]),
    "C": ("C", 4, [4]),
    "G": ("G", 4, [4]),
    "M": ("M", 4, [4]),
}

# Mapping to internal simulation predictor names for M1/M3 compatibility
SCORE_RENAME = {
    "Bi": "score_B_i",
    "Bii": "score_B_ii",
    "Biii": "score_B_iii",
    "Atech": "score_A_tech",
    "Amkt": "score_A_mkt",
    "C": "score_C",
    "G": "score_G",
    "M": "score_M",
}


def score_survey(df_raw: pd.DataFrame, omit_items: set[str] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Reverse-key final items and compute scale composites without leakage."""
    omit_items = omit_items or set()
    df = df_raw.copy()
    scale_items: dict[str, list[str]] = {}

    for scale, (prefix, n_items, rev_indices) in SCALE_DEFS.items():
        cols = []
        for j in range(1, n_items + 1):
            col = f"{prefix}{j}"
            if col in omit_items or col not in df.columns:
                continue
            vals = df[col].astype(np.float64)
            if j in rev_indices:
                vals = 6.0 - vals
            df[f"{col}_scored"] = vals
            cols.append(f"{col}_scored")
        scale_items[scale] = cols
        df[SCORE_RENAME[scale]] = df[cols].mean(axis=1)

    return df, scale_items


def one_way_icc(y: np.ndarray, groups: pd.Series) -> tuple[float, float, float]:
    """Compute one-way random-effects ICC(1) and ANOVA F-test."""
    cats = groups.astype("category").cat.codes.to_numpy()
    unique_g = np.unique(cats)
    k = len(unique_g)
    n = len(y)
    grand_mean = np.mean(y)
    group_means = [np.mean(y[cats == g]) for g in unique_g]
    group_sizes = [np.sum(cats == g) for g in unique_g]

    ss_between = sum(n_g * (m_g - grand_mean) ** 2 for n_g, m_g in zip(group_sizes, group_means))
    ss_within = sum(np.sum((y[cats == g] - m_g) ** 2) for g, m_g in zip(unique_g, group_means))

    ms_between = ss_between / max(1, k - 1)
    ms_within = ss_within / max(1, n - k)
    f_stat = ms_between / max(1e-12, ms_within)
    p_val = float(1.0 - stats.f.cdf(f_stat, k - 1, n - k))

    n0 = (n - sum(ng**2 for ng in group_sizes) / n) / max(1, k - 1)
    tau2 = max(0.0, (ms_between - ms_within) / max(1e-12, n0))
    icc = tau2 / max(1e-12, tau2 + ms_within)
    return float(icc), float(f_stat), p_val


def run_analysis(input_path: Path) -> None:
    df_raw = pd.read_csv(input_path)
    n = len(df_raw)
    print("=" * 80)
    print(f"SURVEY ANALYSIS PIPELINE (N = {n})")
    print(f"Input: {input_path}")
    print("=" * 80)

    df, scale_items = score_survey(df_raw)

    # 1. Reliability
    print("\n--- 1. Scale Reliability ---")
    for scale in SCALE_DEFS:
        sub = df[scale_items[scale]]
        alpha = cronbachs_alpha(sub)
        omega = mcdonalds_omega(sub)
        print(f"  {scale:6s} (k={len(scale_items[scale])}): alpha = {alpha:.3f}, omega = {omega:.3f}")

    # 2. Harman's single-factor & Parallel Analysis & HTMT
    print("\n--- 2. Validity & Method-Bias Screens ---")
    all_36 = [c for cols in scale_items.values() for c in cols]
    harman = harman_first_factor_share(df[all_36])
    pa_factors = parallel_analysis(df[all_36].to_numpy(dtype=np.float64), n_iter=200)
    print(f"  Harman first-factor share (36 items): {harman:.3f}")
    print(f"  Horn's parallel analysis retained factors: {pa_factors}")

    max_htmt = 0.0
    max_pair = ("", "")
    scales = list(SCALE_DEFS.keys())
    for i in range(len(scales)):
        for j in range(i + 1, len(scales)):
            s1, s2 = scales[i], scales[j]
            val = float(htmt(df[scale_items[s1] + scale_items[s2]], {s1: scale_items[s1], s2: scale_items[s2]}))
            if val > max_htmt:
                max_htmt = val
                max_pair = (s1, s2)
    print(f"  Max HTMT: {max_htmt:.3f} ({max_pair[0]} - {max_pair[1]})")

    m_vals = df["score_M"].to_numpy(dtype=np.float64)
    marker_corrs = [
        float(np.corrcoef(m_vals, df[SCORE_RENAME[s]].to_numpy(dtype=np.float64))[0, 1])
        for s in scales if s != "M"
    ]
    print(f"  Marker correlations range: [{min(marker_corrs):.3f}, {max(marker_corrs):.3f}]")

    # 3. Hierarchical OLS (M1, HC3)
    print("\n--- 3. Pre-specified Hierarchical OLS (M1, HC3, standardized) ---")
    z_df = pd.DataFrame(index=df.index)
    for s in ["Bi", "Bii", "Biii", "Atech", "Amkt", "C"]:
        col = SCORE_RENAME[s]
        z_df[col] = (df[col] - df[col].mean()) / df[col].std(ddof=1)

    X1 = z_df[["score_B_i", "score_B_ii", "score_B_iii"]]
    X2 = z_df[["score_B_i", "score_B_ii", "score_B_iii", "score_A_tech", "score_A_mkt"]]
    y = z_df["score_C"].to_numpy(dtype=np.float64)

    m1 = M1HierarchicalOLS().fit(X1, X2, y)
    print(f"  Block 1 R2 = {m1.r2_block1_:.3f}, Block 2 R2 = {m1.r2_block2_:.3f}, Delta R2 = {m1.delta_r2_:.3f}")
    print(f"  H1 Block F = {m1.f_stat_:.2f}, p = {m1.f_pvalue_:.4f}")
    print(f"  H2 Contrast (Bi - Bii) = {m1.contrast_diff_:.3f}, SE = {m1.contrast_se_:.3f}, two-sided p = {m1.contrast_pvalue_:.4f}")

    # 4. Elastic Net Stability Selection (M3)
    print("\n--- 4. Elastic Net Stability Selection (M3, 100 resamples) ---")
    m3 = M3ElasticNet(n_bootstraps=100, random_state=42).fit(X2, y, run_stability=True)
    sorted_pairs = sorted(m3.selection_frequencies_.items(), key=lambda kv: kv[1], reverse=True)
    for (v1, v2), freq in sorted_pairs:
        print(f"  {v1} x {v2}: pi_sel = {freq:.2f}")
    print(f"  Any product >= 0.70: {m3.detected_} (max = {m3.max_selection_freq_:.2f})")

    # 5. Clustering & Covariates & Design-Effect Sensitivity
    print("\n--- 5. Clustering, Covariates & Design-Effect Sensitivity ---")
    y_raw = df["score_C"].to_numpy(dtype=np.float64)
    if "affiliation" in df.columns:
        icc_aff, f_aff, p_aff = one_way_icc(y_raw, df["affiliation"])
        print(f"  Affiliation ICC = {icc_aff:.3f} (F = {f_aff:.2f}, p = {p_aff:.3f})")
    if "department" in df.columns:
        icc_dep, f_dep, p_dep = one_way_icc(y_raw, df["department"])
        print(f"  Department ICC  = {icc_dep:.3f} (F = {f_dep:.2f}, p = {p_dep:.3f})")

    if {"department", "year", "affiliation"}.issubset(df.columns):
        dummies = pd.get_dummies(df[["department", "year", "affiliation"]], drop_first=True, dtype=np.float64)
        X1_cov = pd.concat([X1, dummies], axis=1)
        X2_cov = pd.concat([X2, dummies], axis=1)
        m1_cov = M1HierarchicalOLS().fit(X1_cov, X2_cov, y)
        print(f"  With demographic covariates: H1 Delta R2 = {m1_cov.delta_r2_:.3f} (p = {m1_cov.f_pvalue_:.4f}), Contrast = {m1_cov.contrast_diff_:.3f} (p = {m1_cov.contrast_pvalue_:.4f})")

    print("\n  Design-effect sensitivity (m = 4):")
    t_abs = abs(m1.contrast_diff_ / max(1e-12, m1.contrast_se_))
    for rho in [0.00, 0.05, 0.10, 0.20]:
        deff = 1.0 + (4.0 - 1.0) * rho
        se_inf = np.sqrt(deff)
        f_adj = m1.f_stat_ / deff
        p_f_adj = float(1.0 - stats.f.cdf(f_adj, 2, max(1, n - 6)))
        p_c_adj = float(2.0 * (1.0 - stats.t.cdf(t_abs / se_inf, df=max(1, n - 6))))
        print(f"    rho={rho:.2f}: DEFF={deff:.2f}, SE_factor={se_inf:.3f}, H1 F={f_adj:.2f} (p={p_f_adj:.3f}), Contrast p={p_c_adj:.3f}")

    # 6. Item-overlap sensitivity
    print("\n--- 6. Item-Overlap Sensitivity (Omitting C1; Omitting C1 & Bii2) ---")
    for label, omit in [("Omit C1", {"C1"}), ("Omit C1 & Bii2", {"C1", "Bii2"})]:
        df_o, _ = score_survey(df_raw, omit_items=omit)
        zo = pd.DataFrame({SCORE_RENAME[s]: (df_o[SCORE_RENAME[s]] - df_o[SCORE_RENAME[s]].mean()) / df_o[SCORE_RENAME[s]].std(ddof=1) for s in ["Bi", "Bii", "Biii", "Atech", "Amkt", "C"]})
        m1_o = M1HierarchicalOLS().fit(
            zo[["score_B_i", "score_B_ii", "score_B_iii"]],
            zo[["score_B_i", "score_B_ii", "score_B_iii", "score_A_tech", "score_A_mkt"]],
            zo["score_C"].to_numpy(dtype=np.float64),
        )
        print(f"  {label:16s}: H1 Delta R2 = {m1_o.delta_r2_:.3f} (p = {m1_o.f_pvalue_:.4f}), Contrast = {m1_o.contrast_diff_:.3f} (p = {m1_o.contrast_pvalue_:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run empirical survey analysis pipeline.")
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "data" / "synthetic_mock_survey.csv",
        help="Path to de-identified survey CSV (default: data/synthetic_mock_survey.csv)",
    )
    args = parser.parse_args()
    run_analysis(args.input)


if __name__ == "__main__":
    main()
