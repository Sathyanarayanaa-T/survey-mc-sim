"""Nested Cross-Validation Harness for Econometric and Regularized Models.

Paper: "Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys"
Authors: Sathyanarayanaa T, Siddharth B, Sanjay S, Ashok M, Kumar Ramasamy

Methodological Guarantees:
- Outer CV: 5-fold, repeated twice (10 splits total).
- All fitting (scaling, tuning) occurs strictly inside training folds with zero data leakage.
- Pooled out-of-sample predictions used to compute out-of-sample R^2 and RMSE.
- Full dataset fits compute hypothesis tests (H1, H2), parameter estimates, and stability selection.
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold

from src.methods.m0_baseline import M0Baseline
from src.methods.m1_hierarchical import M1HierarchicalOLS, fit_m1_marker_adjusted, prepare_features
from src.methods.m2_interaction import M2aPreSpecifiedInteraction, M2bAllPairwiseInteractions
from src.methods.m3_elasticnet import M3ElasticNet


PAPER_METHODS = ["M0", "M1", "M2a", "M2b", "M3"]


def run_nested_cv(
    data: pd.DataFrame,
    scenario_dict: dict[str, Any] | None = None,
    methods: list[str] | None = None,
    seed: int = 42,
    n_splits: int = 5,
    n_repeats: int = 2,
    run_stability_selection: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute nested CV harness across paper models.

    Parameters:
    - data: survey DataFrame containing scores and covariates
    - scenario_dict: scenario parameters
    - methods: list of methods to fit (defaults to M0, M1, M2a, M2b, M3)
    - seed: random seed
    - n_splits: outer CV folds (default 5)
    - n_repeats: outer CV repetitions (default 2 -> 10 splits)
    - run_stability_selection: run M3 100-bootstrap stability selection
    """
    if scenario_dict is None:
        scenario_dict = {}

    active_methods = [m.upper() for m in (methods if methods is not None else PAPER_METHODS)]

    nl_form = str(scenario_dict.get("non_linear_form", "interaction"))
    # Pre-specified pair for M2a: (A_tech x B-i for interaction; A_tech x B-iii for threshold)
    if nl_form == "threshold":
        m2a_pair = ("score_A_tech", "score_B_iii")
    else:
        m2a_pair = ("score_A_tech", "score_B_i")

    X_block1, X_block2 = prepare_features(data)
    y = data["score_C"].to_numpy(dtype=np.float64)

    # -------------------------------------------------------------------------
    # 1. Outer Repeated Cross-Validation (Out-of-sample evaluation)
    # -------------------------------------------------------------------------
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    preds_by_method: dict[str, list[float]] = {m: [] for m in active_methods}
    y_test_pooled: list[float] = []

    time_nested_cv: dict[str, float] = {"m3": 0.0}
    time_full_fit: dict[str, float] = {"m3": 0.0}

    split_seed = seed
    for train_idx, test_idx in rkf.split(X_block2):
        split_seed += 1
        X1_train = X_block1.iloc[train_idx]
        X2_train = X_block2.iloc[train_idx]
        y_train = y[train_idx]

        X1_test = X_block1.iloc[test_idx]
        X2_test = X_block2.iloc[test_idx]
        y_test = y[test_idx]

        y_test_pooled.extend(y_test)

        # M0: Baseline mean
        if "M0" in active_methods:
            m0 = M0Baseline().fit(X2_train, y_train)
            preds_by_method["M0"].extend(m0.predict(X2_test))

        # M1: Hierarchical OLS
        if "M1" in active_methods:
            m1 = M1HierarchicalOLS().fit(X1_train, X2_train, y_train)
            preds_by_method["M1"].extend(m1.predict(X2_test))

        # M2a: OLS + pre-specified interaction
        if "M2A" in active_methods:
            m2a = M2aPreSpecifiedInteraction(interaction_pair=m2a_pair).fit(X2_train, y_train)
            preds_by_method["M2A"].extend(m2a.predict(X2_test))

        # M2b: OLS + all 10 pairwise products
        if "M2B" in active_methods:
            m2b = M2bAllPairwiseInteractions().fit(X2_train, y_train)
            preds_by_method["M2B"].extend(m2b.predict(X2_test))

        # M3: ElasticNet
        if "M3" in active_methods:
            t0 = time.perf_counter()
            m3 = M3ElasticNet(random_state=split_seed).fit(X2_train, y_train, run_stability=False)
            preds_by_method["M3"].extend(m3.predict(X2_test))
            time_nested_cv["m3"] += time.perf_counter() - t0

    y_arr = np.array(y_test_pooled)
    total_var = float(np.sum((y_arr - np.mean(y_arr)) ** 2))

    def calc_oos_metrics(preds: list[float]) -> dict[str, float]:
        if len(preds) == 0:
            return {"r2_oos": 0.0, "rmse_oos": 0.0}
        p_arr = np.array(preds)
        ssr = float(np.sum((y_arr - p_arr) ** 2))
        r2 = 1.0 - (ssr / total_var) if total_var > 1e-12 else 0.0
        rmse = float(np.sqrt(np.mean((y_arr - p_arr) ** 2)))
        return {"r2_oos": float(r2), "rmse_oos": float(rmse)}

    oos_metrics = {m: calc_oos_metrics(preds_by_method[m]) for m in active_methods}

    # -------------------------------------------------------------------------
    # 2. Full-Dataset Fits for Inference & Interaction Selection
    # -------------------------------------------------------------------------
    full_fits: dict[str, Any] = {}

    # M1 Hierarchical OLS on full dataset
    m1_full = M1HierarchicalOLS().fit(X_block1, X_block2, y)
    full_fits["m1"] = m1_full

    # M1-adjusted (Lindell-Whitney Marker Technique)
    if "M1" in active_methods and "score_M" in data.columns:
        full_fits["m1_adj"] = fit_m1_marker_adjusted(data)
    else:
        full_fits["m1_adj"] = None

    # M2a Pre-specified interaction
    if "M2A" in active_methods:
        m2a_full = M2aPreSpecifiedInteraction(interaction_pair=m2a_pair).fit(X_block2, y)
        full_fits["m2a"] = m2a_full

    # M2b Holm all-pairs
    if "M2B" in active_methods:
        m2b_full = M2bAllPairwiseInteractions().fit(X_block2, y)
        full_fits["m2b"] = m2b_full

    # M3 ElasticNet with Stability Selection (100 bootstrap resamples)
    if "M3" in active_methods:
        t0 = time.perf_counter()
        has_planted = float(scenario_dict.get("psi", 0.0)) > 0.0
        m3_target = m2a_pair if has_planted else None
        m3_full = M3ElasticNet(
            random_state=seed,
            target_pair=m3_target,
        ).fit(X_block2, y, run_stability=run_stability_selection)
        time_full_fit["m3"] = time.perf_counter() - t0
        full_fits["m3"] = m3_full

    return {
        "oos_metrics": oos_metrics,
        "y_true": y_arr,
        "preds_by_method": preds_by_method,
        "X_block1": X_block1,
        "X_block2": X_block2,
        "y": y,
        "m1": full_fits.get("m1"),
        "m1_adj": full_fits.get("m1_adj"),
        "m2a": full_fits.get("m2a"),
        "m2b": full_fits.get("m2b"),
        "m3": full_fits.get("m3"),
        "timing": {
            "nested_cv": time_nested_cv,
            "full_fit": time_full_fit,
            "null_test": {"m3": 0.0},
        },
    }
