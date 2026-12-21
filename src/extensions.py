"""Simulation extensions module.

Implements:
- A1: Calibrated p-values for H1 and H2 at n=183 (Base and Survey-calibrated DGPs)
- A2: Extra null scenarios for interaction screening (N0-N5 at n in {150, 183})
- A3: Stability selection theoretical bound checks
- A4: Clustered null and complementary-pairs variants
- A5: Deterministic seeding, parallel execution, and Parquet sharding
"""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from joblib import Parallel, delayed

from src.dgp import (
    build_scenario,
    calibrate_scenario,
    draw_scenario_loadings,
    load_config,
)
from src.methods.m1_hierarchical import prepare_features
from src.methods.m2_interaction import ALL_10_PAIRS, PREDICTOR_NAMES, generate_interaction_products
from src.methods.m3_elasticnet import ALL_15_CANDIDATE_TERMS, M3ElasticNet

# Empirical 5-predictor correlation matrix from RIT survey audit (N=183)
# Order: [A_tech, A_mkt, B_i, B_ii, B_iii]
SURVEY_CORR_5 = np.array([
    [1.0000, 0.3388, 0.2587, 0.1716, 0.1919],
    [0.3388, 1.0000, 0.2665, 0.3265, 0.1989],
    [0.2587, 0.2665, 1.0000, 0.2854, 0.1948],
    [0.1716, 0.3265, 0.2854, 1.0000, 0.2833],
    [0.1919, 0.1989, 0.1948, 0.2833, 1.0000],
], dtype=np.float64)

ROOT_SEED = np.random.SeedSequence(20261124)


def get_rng(scenario_id: int, rep: int) -> np.random.Generator:
    """Independent child RNG stream per (scenario, replication) (SPEC Rule 8/9)."""
    child_seq = np.random.SeedSequence(entropy=ROOT_SEED.entropy, spawn_key=(99, scenario_id, rep))
    return np.random.default_rng(child_seq)


def generate_extended_dataset(
    scenario_type: str,
    n: int = 183,
    rng: np.random.Generator | None = None,
    seed: int = 42,
    base_scenario: dict[str, Any] | None = None,
    psi_q: float = 0.0,
    icc: float = 0.0,
    cluster_size: int = 4,
) -> pd.DataFrame:
    """Generate synthetic dataset tailored for extension experiments.

    Supports:
    - 'h1_null_base': base DGP with beta_A = 0
    - 'h1_null_survey': survey-calibrated correlation with beta_A = 0
    - 'h2_null_base': base DGP with beta_Bi = beta_Bii = 0.15
    - 'h2_null_survey': survey correlation with beta_Bi = beta_Bii = 0.15
    - 'N0_baseline': standard base linear null (psi = 0)
    - 'N1_high_corr': contextual correlation rho = 0.50
    - 'N2_survey_corr': survey correlation matrix for 5 predictors
    - 'N3_heteroscedastic': heteroscedastic error eps * exp(0.5 * B_i)
    - 'N4_ceiling_shift': ceiling shift +0.6
    - 'N5_curvature': quadratic main effect Bi^2 - 1 (residualized against linear terms)
    - 'clustered_null': team random intercept with specified ICC
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    if base_scenario is None:
        base_scenario = build_scenario({"n": n})
    else:
        base_scenario = copy.deepcopy(base_scenario)
        base_scenario["n"] = n

    scenario_dict = copy.deepcopy(base_scenario)

    # Apply scenario-specific overrides
    if scenario_type == "N1_high_corr":
        scenario_dict["latent_correlations"] = {
            "B_i_B_ii": 0.50,
            "B_i_B_iii": 0.50,
            "B_ii_B_iii": 0.50,
        }
    elif scenario_type == "N4_ceiling_shift":
        scenario_dict["ceiling_shift"] = 0.6
    elif scenario_type in ("h1_null_base", "h1_null_survey"):
        scenario_dict["linear_weights"] = {
            "A_tech": 0.0,
            "A_mkt": 0.0,
            "B_i": 0.20,
            "B_ii": 0.10,
            "B_iii": 0.15,
        }
    elif scenario_type in ("h2_null_base", "h2_null_survey"):
        scenario_dict["linear_weights"] = {
            "A_tech": 0.30,
            "A_mkt": 0.15,
            "B_i": 0.15,
            "B_ii": 0.15,
            "B_iii": 0.15,
        }

    loadings = draw_scenario_loadings(scenario_dict)
    cal = calibrate_scenario(scenario_dict)

    # 1. Latent Factors
    use_survey_corr = scenario_type in ("h1_null_survey", "h2_null_survey", "N2_survey_corr")

    if use_survey_corr:
        latents_5 = rng.multivariate_normal(np.zeros(5), SURVEY_CORR_5, size=n)
        A_tech = latents_5[:, 0]
        A_mkt  = latents_5[:, 1]
        B_i    = latents_5[:, 2]
        B_ii   = latents_5[:, 3]
        B_iii  = latents_5[:, 4]
    else:
        B = rng.multivariate_normal([0.0, 0.0, 0.0], cal["Sigma_B"], size=n)
        B_i = B[:, 0]
        B_ii = B[:, 1]
        B_iii = B[:, 2]

        u = rng.multivariate_normal([0.0, 0.0], cal["Sigma_u"], size=n)
        w_A_tech = cal["w_A_tech"]
        w_A_mkt  = cal["w_A_mkt"]
        A_tech = w_A_tech[0] * B_i + w_A_tech[2] * B_iii + u[:, 0]
        A_mkt  = w_A_mkt[1] * B_ii + w_A_mkt[2] * B_iii + u[:, 1]

    # 2. Linear Signal
    lin_w = scenario_dict["linear_weights"]
    L_0 = (
        float(lin_w["A_tech"]) * A_tech
        + float(lin_w["A_mkt"]) * A_mkt
        + float(lin_w["B_i"]) * B_i
        + float(lin_w["B_ii"]) * B_ii
        + float(lin_w["B_iii"]) * B_iii
    )

    r2_target = float(scenario_dict.get("r2_target", 0.35))
    var_L0 = float(np.var(L_0))
    if var_L0 < 1e-8:
        var_L0 = 1.0

    # Non-linear term handling
    non_linear_part = np.zeros(n, dtype=np.float64)

    if scenario_type == "N5_curvature" and psi_q > 0.0:
        # N5: Curvature null - quadratic main effect residualised against linear terms only
        q_raw = B_i**2 - 1.0
        X_lin = np.column_stack([np.ones(n), A_tech, A_mkt, B_i, B_ii, B_iii])
        # Orthogonalise against linear predictors
        coefs, _, _, _ = np.linalg.lstsq(X_lin, q_raw, rcond=None)
        q_res = q_raw - X_lin @ coefs
        var_q_res = float(np.var(q_res))
        if var_q_res > 1e-8:
            q_scaled = q_res * np.sqrt(psi_q / var_q_res)
        else:
            q_scaled = np.zeros(n)
        non_linear_part = q_scaled

        # Linear part scaled to (r2_target - psi_q)
        lin_target_var = max(0.0, r2_target - psi_q)
        k_lin = np.sqrt(lin_target_var / var_L0)
    else:
        k_lin = np.sqrt(r2_target / var_L0)

    linear_part = k_lin * L_0

    # 3. Noise Component
    sigma_target = np.sqrt(max(0.0, 1.0 - r2_target))

    if scenario_type == "N3_heteroscedastic":
        # Heteroscedastic noise rescaled so total R2 is preserved
        eps = rng.normal(size=n) * np.exp(0.5 * B_i)
        eps *= sigma_target / (eps.std() + 1e-12)
        noise = eps
    elif icc > 0.0:
        # Clustered null: team random intercept
        n_clusters = int(np.ceil(n / cluster_size))
        sigma_cluster = np.sqrt(icc * (1.0 - r2_target))
        sigma_ind = np.sqrt((1.0 - icc) * (1.0 - r2_target))
        cluster_effects = rng.normal(0.0, sigma_cluster, size=n_clusters)
        cluster_ids = np.repeat(np.arange(n_clusters), cluster_size)[:n]
        noise = cluster_effects[cluster_ids] + rng.normal(0.0, sigma_ind, size=n)
    else:
        noise = rng.normal(0.0, sigma_target, size=n)

    C = linear_part + non_linear_part + noise

    # Latent G (general intent)
    w_G_B_ii = cal.get("w_G_B_ii", 0.15)
    w_G_B_i  = cal.get("w_G_B_i", 0.15)
    w_C      = cal.get("w_C", 0.40)
    var_uG   = cal.get("var_uG", 0.50)
    u_G = rng.normal(0.0, np.sqrt(max(0.0, var_uG)), size=n)
    G = w_G_B_ii * B_ii + w_G_B_i * B_i + w_C * C + u_G

    # 4. Measurement Model (Likert Items)
    construct_latents: dict[str, np.ndarray] = {
        "A_tech": A_tech,
        "A_mkt": A_mkt,
        "B_i": B_i,
        "B_ii": B_ii,
        "B_iii": B_iii,
        "C": C,
        "G": G,
        "M": np.zeros(n, dtype=np.float64),
    }

    cut_points = np.array(scenario_dict.get("cut_points", [-1.5, -0.5, 0.5, 1.5]))
    shift = float(scenario_dict.get("ceiling_shift", 0.3))
    gamma = float(scenario_dict.get("gamma", 0.0))
    a = rng.normal(0.0, 1.0, size=n) if gamma > 0.0 else np.zeros(n)
    rev_indices_cfg = scenario_dict.get("reverse_keyed_indices", {})
    rev_score_max = int(scenario_dict.get("reverse_score_max", 6))

    item_columns: dict[str, np.ndarray] = {}
    scored_items_by_construct: dict[str, list[str]] = {k: [] for k in construct_latents}

    for construct, theta in construct_latents.items():
        lam = loadings[construct]
        n_items = len(lam)
        rev_indices = set(rev_indices_cfg.get(construct, []))

        for j in range(n_items):
            lam_j = lam[j]
            is_rev = j in rev_indices
            eff_lam_j = -lam_j if is_rev else lam_j
            subst_signal = eff_lam_j * theta

            var_e = max(0.0, 1.0 - lam_j**2)
            e_j = rng.normal(0.0, np.sqrt(var_e), size=n)
            x_star = subst_signal + gamma * a + e_j

            std_x = np.std(x_star)
            x_star_std = (x_star - np.mean(x_star)) / (std_x + 1e-12)

            item_shift = -shift if is_rev else shift
            raw_category = np.digitize(x_star_std + item_shift, cut_points) + 1
            scored_value = rev_score_max - raw_category if is_rev else raw_category

            col_name = f"{construct}_{j + 1}"
            item_columns[col_name] = scored_value
            scored_items_by_construct[construct].append(col_name)

    # 5. Build DataFrame with Composite Scores and Covariates
    df = pd.DataFrame(item_columns)
    for construct, cols in scored_items_by_construct.items():
        df[f"score_{construct}"] = df[cols].mean(axis=1)

    # Covariates
    df["semester"] = rng.choice([6, 7, 8], size=n)
    for c_flag in ["covar_prototype", "covar_hackathon", "covar_internship"]:
        df[c_flag] = rng.binomial(1, 0.40, size=n)

    if icc > 0.0:
        df["team_id"] = cluster_ids

    return df


def evaluate_h1_h2(df: pd.DataFrame, cluster_col: str | None = None) -> dict[str, float]:
    """Evaluate Block F-test (H1) and directional contrast (H2) on synthetic survey."""
    X_block1, X_block2 = prepare_features(df)
    y = df["score_C"].to_numpy(dtype=np.float64)
    n = len(y)

    # 1. Block 1 OLS
    X1_const = sm.add_constant(X_block1, has_constant="add")
    m1_b1 = sm.OLS(y, X1_const).fit()
    r2_1 = float(m1_b1.rsquared)

    # 2. Block 2 OLS (full)
    X2_const = sm.add_constant(X_block2, has_constant="add")
    m1_b2 = sm.OLS(y, X2_const).fit()
    r2_2 = float(m1_b2.rsquared)

    delta_r2 = max(0.0, r2_2 - r2_1)
    q = 2  # A_tech, A_mkt
    k2 = X2_const.shape[1] - 1
    df_resid = max(1, n - k2 - 1)
    f_stat = (delta_r2 / q) / max(1e-12, (1.0 - r2_2) / df_resid)
    p_f = float(1.0 - stats.f.cdf(f_stat, q, df_resid))

    # HC3 Robust results
    if cluster_col is not None and cluster_col in df.columns:
        groups = df[cluster_col].values
        m1_b2_robust = m1_b2.get_robustcov_results(cov_type="cluster", groups=groups)
    else:
        m1_b2_robust = m1_b2.get_robustcov_results(cov_type="HC3")

    cols2 = list(X2_const.columns)
    idx_bi = cols2.index("score_B_i")
    idx_bii = cols2.index("score_B_ii")

    b_diff = float(m1_b2_robust.params[idx_bi] - m1_b2_robust.params[idx_bii])
    cov_mat = m1_b2_robust.cov_params()
    var_diff = cov_mat[idx_bi, idx_bi] + cov_mat[idx_bii, idx_bii] - 2.0 * cov_mat[idx_bi, idx_bii]
    se_diff = float(np.sqrt(max(1e-12, var_diff)))
    t_contrast = b_diff / se_diff
    p_contrast = float(2.0 * (1.0 - stats.norm.cdf(abs(t_contrast))))

    return {
        "r2_block1": r2_1,
        "r2_block2": r2_2,
        "delta_r2": delta_r2,
        "f_stat": float(f_stat),
        "p_f": p_f,
        "h1_rejected": float(p_f < 0.05),
        "h1_p_le_018": float(p_f <= 0.0181),
        "contrast_b_diff": b_diff,
        "contrast_se": se_diff,
        "contrast_t": float(t_contrast),
        "contrast_p": p_contrast,
        "h2_rejected": float(p_contrast < 0.05),
        "h2_contrast_ge_survey": float(abs(t_contrast) >= 2.3393),
    }


def evaluate_interaction_screening(
    df: pd.DataFrame,
    seed: int = 42,
    resample_method: str = "bootstrap",
) -> dict[str, Any]:
    """Fit M2b, M2c (FDR), and M3 to test interaction screening under the null."""
    _, X_block2 = prepare_features(df)
    y = df["score_C"].to_numpy(dtype=np.float64)

    # 1. M2b: OLS + 10 pairwise products with Holm correction
    prod_df = generate_interaction_products(X_block2, ALL_10_PAIRS)
    X_full = pd.concat([X_block2, prod_df], axis=1)
    X_const = sm.add_constant(X_full, has_constant="add")

    ols_fit = sm.OLS(y, X_const).fit()
    ols_hc3 = ols_fit.get_robustcov_results(cov_type="HC3")

    cols = list(X_const.columns)
    prod_cols = [f"{p[0]}_x_{p[1]}" for p in ALL_10_PAIRS]
    pvals = [float(ols_hc3.pvalues[cols.index(pc)]) for pc in prod_cols]

    # Holm-Bonferroni (M2b)
    reject_holm, corr_p_holm, _, _ = multipletests(pvals, alpha=0.05, method="holm")
    m2b_detected = bool(np.any(reject_holm))

    # Unadjusted OLS (M2c: post hoc comparator, alpha = 0.05)
    m2c_detected = bool(np.any(np.asarray(pvals, dtype=np.float64) < 0.05))

    # 2. M3: ElasticNet Stability Selection (100 resamples)
    m3 = M3ElasticNet(
        random_state=seed,
        resample_method=resample_method,
    ).fit(X_block2, y, run_stability=True)

    out: dict[str, Any] = {
        "m2b_detected": float(m2b_detected),
        "m2b_min_raw_p": float(np.min(pvals)),
        "m2b_min_corr_p": float(np.min(corr_p_holm)),
        "m2c_detected": float(m2c_detected),
        "m3_detected": float(m3.detected_),
        "m3_max_product_freq": float(m3.max_product_selection_freq_),
        "m3_avg_q": float(m3.avg_terms_selected_q_),
        "m3_selection_frequencies_15": m3.selection_frequencies_15_,
    }
    for pair in ALL_10_PAIRS:
        out[f"m3_freq_{pair[0]}_x_{pair[1]}"] = float(m3.selection_frequencies_.get(pair, 0.0))
    return out
