# Simulation Extension Plan: Calibrated Inference, Interaction Screening Nulls & Stability Selection

**Study:** Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys  
**Target Repository:** `survey-mc-sim`  
**Date:** November 23, 2026  
**Commit Requirement:** This plan is committed prior to launching the extension simulations.

---

## 1. Overview and Objectives

This extension suite addresses methodological review requirements by executing calibrated inference benchmarks and rigorous stress tests for interaction screening:
1. **Calibrated $p$-Values (A1)**: Resolves potential Type I inflation of the hierarchical $F$-test with noisy Likert composites by simulating $R=5,000$ null replications at the empirical sample size ($n=183$) under both base and survey-calibrated correlation structures, evaluating the empirical validity of $p = 0.018$.
2. **Interaction Screening Under Misspecification (A2)**: Tests Holm-corrected OLS ($M_{2b}$) and Elastic Net Stability Selection ($M_{3}$) across six challenging null structures ($N_0$–$N_5$) with $\psi=0$ at $n \in \{150, 183\}$, specifically evaluating robustness to collinearity, heteroscedasticity, ceiling shifts, and pure non-linear curvature without interaction ($N_5$).
3. **Stability-Selection Error Control Bounds (A3)**: Audits the theoretical Meinshausen and Bühlmann (2010) finite-sample bound on expected false discoveries ($E[V]$) using logged per-fit model sizes ($q$).
4. **Clustering & Resampling Extensions (A4)**: Evaluates clustered standard error corrections under small-team designs and complementary-pairs stability selection.
5. **Reproducibility & Run Discipline (A5)**: Provides isolated scenario sharding, execution timing budgets, reproducible seed streams, and master shell automation (`scripts/run_extensions.sh`).

---

## 2. Detailed Work Breakdown

### Part A1: Calibrated $p$-Value for $H_1$ and $H_2$ Contrast ($n=183$, $R=5,000$)

#### Motivation
In small-sample survey research with Likert composites, classical OLS $F$-tests can exhibit mild size distortion under correlated errors and measurement error. We empirically calibrate the nominal $p$-value observed in the RIT survey data ($p = 0.0181$, Block 2 gain $\Delta R^2 = 0.0308$) by generating the exact empirical null distribution.

#### Design & DGPs
- **Sample Size**: $n = 183$ (exact valid sample size from RIT survey audit).
- **Replications**: $R = 5,000$ per setting ($10,000$ total).
- **Settings**:
  1. `h1_calibrated_base_n183`: Base DGP with true resilience weights $\beta_{A_{\text{tech}}} = \beta_{A_{\text{mkt}}} = 0$ and base latent correlation structure.
  2. `h1_calibrated_survey_n183`: Survey-calibrated DGP, where the 5 latent predictors reflect the empirical correlation matrix from the RIT survey:
     $$\mathbf{R}_{\text{survey}} = \begin{pmatrix} 1.000 & 0.339 & 0.259 & 0.172 & 0.192 \\ 0.339 & 1.000 & 0.266 & 0.326 & 0.199 \\ 0.259 & 0.266 & 1.000 & 0.285 & 0.195 \\ 0.172 & 0.326 & 0.285 & 1.000 & 0.283 \\ 0.192 & 0.199 & 0.195 & 0.283 & 1.000 \end{pmatrix}$$
     with true outcome weights set strictly to zero for resilience ($w_{A} = 0$).

#### Targets & Metrics
- Full vector of $R = 5,000$ simulated $F$-test $p$-values and directional contrast statistics $t_{\text{contrast}} = (\hat{\beta}_{B\text{-}i} - \hat{\beta}_{B\text{-}ii}) / \text{SE}_{\text{HC3}}$.
- Empirical rejection rate at nominal $\alpha = 0.05$.
- Calibrated $p$-value: fraction of null replications where $p_F \le 0.0181$.
- Calibrated contrast $p$-value: fraction of null replications exceeding the observed empirical test statistic $|t| \ge 2.339$.

---

### Part A2: Extra Null Scenarios for Interaction Screening ($n \in \{150, 183\}$, $R=1,000$)

#### Motivation
Testing whether interaction screening tools falsely flag bilinear interactions when the true interaction effect is absent ($\psi = 0$), particularly under severe non-normality, heteroscedasticity, or unmodelled non-linear curvature (quadratic main effects).

#### Scenarios ($R = 1,000$ each, $\psi = 0$)
| Scenario ID | Name | Description & DGP Modification |
| :--- | :--- | :--- |
| **$N_0$** | Baseline Null | Base linear DGP with $\psi = 0$ at $n=183$ (and reference at $n=150$). |
| **$N_1$** | High Latent Correlation | Contextual correlations between $B\text{-}i, B\text{-}ii, B\text{-}iii$ elevated to $\rho = 0.50$. |
| **$N_2$** | Survey Correlation | Predictor covariance matched to empirical survey correlation matrix. |
| **$N_3$** | Heteroscedastic Noise | Noise variance conditional on technical exposure: $\epsilon_i \sim \mathcal{N}(0, 1) \times \exp(0.5 B_i)$, rescaled to preserve target $R^2 = 0.35$. |
| **$N_4$** | Severe Ceiling Shift | Likert discretization threshold shifted by $+0.6$ on scored scale. |
| **$N_5$** | Curvature Null | Planted quadratic main effect $q = B_i^2 - 1$, residualized strictly against the 5 linear terms ($\mathbf{X}_{\text{lin}}$), scaled to variance share $\psi_q \in \{0.03, 0.08\}$, with **zero** true bilinear interaction. |

#### Estimator Tracking & Model Logging
- **$M_{2b}$**: OLS with all 10 pairwise products, family-wise error controlled by Holm-Bonferroni.
- **$M_3$**: Elastic Net Stability Selection (100 bootstrap resamples, threshold $\pi_{\text{thr}} = 0.70$).
- **Telemetry Enhancements in $M_3$** (new non-breaking columns):
  - `m3_selection_frequencies`: Full 15-dimensional vector of selection frequencies $\pi_k$.
  - `m3_avg_terms_selected_q`: Average number of active non-zero terms selected per bootstrap fit ($q$).
  - `m3_max_product_freq`: Maximum selection frequency among the 10 pairwise products.
  - `m3_false_discoveries`: Indicator if any of the 10 pairwise products exceeded $\pi_{\text{thr}} = 0.70$.
- **Reported Statistics**:
  - Family-Wise Error Rate (FWER) for $M_{2b}$ and $M_3$.
  - Monte Carlo Standard Error: $\text{MCSE} = \sqrt{\hat{p}(1 - \hat{p}) / R}$.
  - Mean active terms per resample ($q$).

---

### Part A3: Stability-Selection Theoretical Bound Check

#### Methodology
According to Meinshausen and Bühlmann (2010) (Theorem 1), for a chosen selection threshold $\pi_{\text{thr}} \in (0.5, 1)$ and average number of selected variables $q$:
$$E[V] \le \frac{q^2}{(2\pi_{\text{thr}} - 1) p}$$
where $p = 15$ (5 linear terms + 10 pairwise interaction candidates).

#### Execution
- Evaluate the theoretical bound $E[V]$ using empirical $q$ from scenarios $N_0$–$N_5$ at $\pi_{\text{thr}} = 0.70$.
- Compare the analytical upper bound $E[V]$ with the empirical false discovery count $V_{\text{emp}}$.
- Document bound conservativeness to substantiate why empirical Monte Carlo calibration is mandatory in small-sample Likert surveys.

---

### Part A4: Optional Extensions

1. **Clustered Null Design**:
   - Introduce student venture teams of size $k = 4$ ($M = 46$ clusters at $n=184$).
   - Team-level random intercept $u_{\text{team}} \sim \mathcal{N}(0, \sigma^2_{\text{team}})$ with Intra-Cluster Correlation $\text{ICC} \in \{0.05, 0.10\}$.
   - Compare Type I error rates between standard HC3 and Cameron-Gelbach-Miller cluster-robust standard errors.
2. **Complementary-Pairs Stability Selection**:
   - Implement subsampling without replacement on complementary halves ($n/2$) vs standard bootstrap resampling (Shah & Samworth, 2013).

---

### Part A5: Execution Discipline and Reproducibility

1. **Deterministic Seeding Architecture**:
   - Master seed root: `np.random.SeedSequence(20261124)`.
   - Independent child seed per scenario and replication:
     `SeedSequence(entropy=ROOT.entropy, spawn_key=(99, scn_id, rep))`
2. **Timing & Budgeting**:
   - Single-rep benchmark of $M_3$ with 100 bootstrap fits.
   - Multiprocessing via `joblib` using all available physical cores (`n_jobs = N_JOBS`).
3. **Artifact Storage**:
   - New Parquet shards stored in `results/ext_*.parquet` to preserve all baseline shards intact.
   - Summary statistics exported to `report/tables/` as versioned CSV and LaTeX tables.
   - Master execution script: `scripts/run_extensions.py` / `scripts/run_extensions.sh`.
4. **Baseline Invariance Check**:
   - Re-run baseline sanity check on original shards to guarantee zero regression on existing paper artifacts.
