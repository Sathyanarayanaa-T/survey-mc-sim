"""Method M3: Elastic Net with Pairwise Products & Stability Selection.

SPEC.md Section 5 (line 92) & Supplement S6.1:
- Predictors: 5 main effects (and covariates) as unpenalized linear controls
  via Frisch-Waugh-Lovell (FWL) projection; 10 pairwise products formed from
  mean-centered predictors, standardized to unit variance.
- Hyperparameter tuning: ElasticNetCV with l1_ratio in {0.5, 0.9, 1.0},
  100 log-spaced penalty values (alphas=100), inner CV (5-fold default;
  3-fold at n <= 50), 1-SE rule.
- Interaction detection via stability selection:
  100 bootstrap refits (retuning penalty inside each resample); an interaction
  is detected if any product term is selected in at least 70% of them.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.methods.m2_interaction import ALL_10_PAIRS, PREDICTOR_NAMES, generate_interaction_products

ALL_15_CANDIDATE_TERMS = PREDICTOR_NAMES + [f"{p[0]}_x_{p[1]}" for p in ALL_10_PAIRS]
NONZERO_TOL = 1e-5


class M3ElasticNet:
    """Elastic Net regression with FWL unpenalized controls, 1-SE rule, and stability selection."""

    def __init__(
        self,
        l1_ratios: list[float] | None = None,
        use_one_se_rule: bool = True,
        n_bootstraps: int = 100,
        stability_threshold: float = 0.70,
        inner_cv_folds: int = 5,
        random_state: int = 42,
        resample_method: str = "bootstrap",
        n_alphas: int = 100,
        target_pair: tuple[str, str] | None = None,
    ) -> None:
        self.l1_ratios = l1_ratios if l1_ratios is not None else [0.5, 0.9, 1.0]
        self.use_one_se_rule = use_one_se_rule
        self.n_bootstraps = n_bootstraps
        self.stability_threshold = stability_threshold
        self.inner_cv_folds = inner_cv_folds
        self.random_state = random_state
        self.resample_method = resample_method
        self.n_alphas = n_alphas
        self.target_pair = target_pair

        self.predictor_means_: pd.Series | None = None
        self.ctrl_scaler_: StandardScaler | None = None
        self.prod_scaler_: StandardScaler | None = None
        self.beta_ctrl_: np.ndarray | None = None
        self.model_: ElasticNet | None = None
        self.best_l1_ratio_: float = 1.0
        self.best_alpha_: float = 0.1
        self.feature_names_: list[str] = []
        self.control_cols_: list[str] = []
        self.product_cols_: list[str] = [f"{p[0]}_x_{p[1]}" for p in ALL_10_PAIRS]

        # Stability selection outputs
        self.selection_frequencies_: dict[tuple[str, str], float] = {}
        self.selection_frequencies_15_: dict[str, float] = {}
        self.resample_terms_selected_: list[int] = []
        self.avg_terms_selected_q_: float = 0.0
        self.detected_: bool = False
        self.target_detected_: bool = False
        self.target_selection_freq_: float = 0.0
        self.max_selection_freq_: float = 0.0
        self.max_product_selection_freq_: float = 0.0
        self.top1_pair_: tuple[str, str] = ALL_10_PAIRS[0]
        self.time_full_fit_: float = 0.0
        self.time_stability_: float = 0.0

    def _build_centered_products(
        self,
        X_block2: pd.DataFrame,
        predictor_means: pd.Series | None = None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Mean-center the 5 predictors and form all 10 pairwise products."""
        pred_cols = [c for c in PREDICTOR_NAMES if c in X_block2.columns]
        if predictor_means is None:
            predictor_means = X_block2[pred_cols].mean(axis=0)
        X_centered = X_block2.copy()
        X_centered[pred_cols] = X_block2[pred_cols] - predictor_means[pred_cols]
        prod_df = generate_interaction_products(X_centered, ALL_10_PAIRS)
        return prod_df, predictor_means

    def _tune_with_one_se_rule(
        self,
        Z_res: np.ndarray,
        y_res: np.ndarray,
        cv_splits: int,
        rng_seed: int,
    ) -> tuple[float, float]:
        """Tune l1_ratio and alpha using ElasticNetCV with the 1-SE rule."""
        n = len(y_res)
        k_folds = max(2, min(cv_splits, n))
        cv = KFold(n_splits=k_folds, shuffle=True, random_state=rng_seed)

        encv = ElasticNetCV(
            l1_ratio=self.l1_ratios,
            cv=cv,
            alphas=self.n_alphas,
            fit_intercept=False,
            max_iter=3000,
            random_state=rng_seed,
            n_jobs=1,
        )
        encv.fit(Z_res, y_res)

        # mse_path_ shape: (n_l1, n_alphas, n_folds)
        mse_path = encv.mse_path_
        if mse_path.ndim == 2:
            mse_path = mse_path[np.newaxis, :, :]

        mean_mse = np.mean(mse_path, axis=2)
        se_mse = np.std(mse_path, axis=2) / np.sqrt(k_folds)

        min_idx = np.unravel_index(np.argmin(mean_mse), mean_mse.shape)
        min_mse = mean_mse[min_idx]
        min_se = se_mse[min_idx]
        threshold = min_mse + min_se

        if not self.use_one_se_rule:
            best_l1 = float(self.l1_ratios[min_idx[0]])
            best_alpha = float(encv.alphas_[min_idx[0]][min_idx[1]])
            return best_l1, best_alpha

        # 1-SE rule: among all (l1, alpha) within 1-SE threshold, choose largest alpha
        eligible = np.where(mean_mse <= threshold)
        best_alpha = -1.0
        best_l1 = float(self.l1_ratios[0])
        for l1_idx, a_idx in zip(eligible[0], eligible[1]):
            alpha_val = float(encv.alphas_[l1_idx][a_idx])
            if alpha_val > best_alpha:
                best_alpha = alpha_val
                best_l1 = float(self.l1_ratios[l1_idx])

        return best_l1, best_alpha

    def _fit_fwl_single(
        self,
        X_block2: pd.DataFrame,
        y_arr: np.ndarray,
        cv_folds: int,
        rng_seed: int,
    ) -> tuple[ElasticNet, float, float, pd.Series, StandardScaler, StandardScaler, np.ndarray]:
        """Center predictors, standardize, FWL-project out linear controls, and tune/fit ElasticNet."""
        prod_df, pred_means = self._build_centered_products(X_block2)

        ctrl_scaler = StandardScaler()
        X_ctrl_scaled = ctrl_scaler.fit_transform(X_block2.to_numpy(dtype=np.float64))

        prod_scaler = StandardScaler()
        Z_scaled = prod_scaler.fit_transform(prod_df.to_numpy(dtype=np.float64))

        n = len(y_arr)
        X_ctrl_const = np.column_stack([np.ones(n, dtype=np.float64), X_ctrl_scaled])

        # Frisch-Waugh-Lovell projection: residualize y and Z against unpenalized linear controls
        coef_y, _, _, _ = np.linalg.lstsq(X_ctrl_const, y_arr, rcond=None)
        y_res = y_arr - X_ctrl_const @ coef_y

        coef_Z, _, _, _ = np.linalg.lstsq(X_ctrl_const, Z_scaled, rcond=None)
        Z_res = Z_scaled - X_ctrl_const @ coef_Z

        best_l1, best_alpha = self._tune_with_one_se_rule(Z_res, y_res, cv_folds, rng_seed)

        model = ElasticNet(
            l1_ratio=best_l1,
            alpha=best_alpha,
            fit_intercept=False,
            max_iter=3000,
            random_state=rng_seed,
        )
        model.fit(Z_res, y_res)

        # Recover implied unpenalized control coefficients for prediction
        beta_ctrl, _, _, _ = np.linalg.lstsq(
            X_ctrl_const, y_arr - Z_scaled @ model.coef_, rcond=None
        )

        return model, best_l1, best_alpha, pred_means, ctrl_scaler, prod_scaler, beta_ctrl

    def fit(
        self,
        X_block2: pd.DataFrame,
        y: pd.Series | np.ndarray,
        run_stability: bool = True,
    ) -> M3ElasticNet:
        """Fit ElasticNet model and optionally run stability selection."""
        y_arr = np.asarray(y, dtype=np.float64)
        n = len(y_arr)

        self.control_cols_ = list(X_block2.columns)
        self.feature_names_ = self.control_cols_ + self.product_cols_

        # Adjust inner CV folds for small n (SPEC Section 5: 3-fold at n <= 50)
        cv_folds = 3 if n <= 50 else self.inner_cv_folds

        t_start_fit = time.perf_counter()
        (
            self.model_,
            self.best_l1_ratio_,
            self.best_alpha_,
            self.predictor_means_,
            self.ctrl_scaler_,
            self.prod_scaler_,
            self.beta_ctrl_,
        ) = self._fit_fwl_single(X_block2, y_arr, cv_folds, self.random_state)
        self.time_full_fit_ = time.perf_counter() - t_start_fit
        self.time_stability_ = 0.0

        if not run_stability:
            return self

        # ---------------------------------------------------------------------
        # Stability Selection (100 resamples, retuning inside each resample)
        # ---------------------------------------------------------------------
        t_start_stab = time.perf_counter()
        rng = np.random.default_rng(self.random_state + 500)

        selection_counts = np.zeros(len(ALL_10_PAIRS), dtype=np.int64)
        resample_terms_selected: list[int] = []

        if self.resample_method == "complementary_pairs":
            n_pairs = max(1, self.n_bootstraps // 2)
            half_n = max(2, n // 2)
            subsamples = []
            for _ in range(n_pairs):
                perm = rng.permutation(n)
                subsamples.append(perm[:half_n])
                subsamples.append(perm[half_n:])
        else:
            subsamples = [rng.choice(n, size=n, replace=True) for _ in range(self.n_bootstraps)]

        n_fits = len(subsamples)
        for sub_idx in subsamples:
            X_sub = X_block2.iloc[sub_idx].reset_index(drop=True)
            y_sub = y_arr[sub_idx]
            sub_cv_folds = 3 if len(sub_idx) <= 50 else self.inner_cv_folds
            sub_seed = int(rng.integers(1, 1_000_000))

            boot_model, _, _, _, _, _, _ = self._fit_fwl_single(
                X_sub, y_sub, sub_cv_folds, sub_seed
            )

            # Check non-zero coefficients for each of the 10 penalized interaction products
            n_sel_in_resample = 0
            for i in range(len(ALL_10_PAIRS)):
                if abs(boot_model.coef_[i]) > NONZERO_TOL:
                    selection_counts[i] += 1
                    n_sel_in_resample += 1
            resample_terms_selected.append(n_sel_in_resample)

        freqs = selection_counts / n_fits
        self.selection_frequencies_ = {pair: float(f) for pair, f in zip(ALL_10_PAIRS, freqs)}
        # 5 linear main effects are unpenalized controls (pi = 1.00 by specification)
        self.selection_frequencies_15_ = {p: 1.0 for p in PREDICTOR_NAMES if p in self.control_cols_}
        for pair, f in zip(ALL_10_PAIRS, freqs):
            self.selection_frequencies_15_[f"{pair[0]}_x_{pair[1]}"] = float(f)

        self.resample_terms_selected_ = resample_terms_selected
        self.avg_terms_selected_q_ = float(np.mean(resample_terms_selected))

        self.max_selection_freq_ = float(np.max(freqs))
        self.max_product_selection_freq_ = self.max_selection_freq_
        self.detected_ = bool(self.max_selection_freq_ >= self.stability_threshold)

        if self.target_pair is not None and self.target_pair in self.selection_frequencies_:
            self.target_selection_freq_ = float(self.selection_frequencies_[self.target_pair])
            self.target_detected_ = bool(self.target_selection_freq_ >= self.stability_threshold)
        else:
            self.target_selection_freq_ = 0.0
            self.target_detected_ = False

        best_idx = int(np.argmax(freqs))
        self.top1_pair_ = ALL_10_PAIRS[best_idx]
        self.time_stability_ = time.perf_counter() - t_start_stab

        return self

    def predict(self, X_block2: pd.DataFrame) -> np.ndarray:
        """Predict outcomes for new data using the fitted FWL ElasticNet model."""
        prod_df, _ = self._build_centered_products(X_block2, predictor_means=self.predictor_means_)
        X_ctrl_scaled = self.ctrl_scaler_.transform(X_block2.to_numpy(dtype=np.float64))
        Z_scaled = self.prod_scaler_.transform(prod_df.to_numpy(dtype=np.float64))
        X_ctrl_const = np.column_stack([np.ones(len(X_block2), dtype=np.float64), X_ctrl_scaled])
        preds = X_ctrl_const @ self.beta_ctrl_ + Z_scaled @ self.model_.coef_
        return np.asarray(preds, dtype=np.float64)
