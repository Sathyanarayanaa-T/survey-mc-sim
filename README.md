# Small-Sample Likert Surveys: A Monte Carlo Benchmark and a Case Study on Engineering Students' Deeptech Venture Commitment

**Authors:**
* **Sathyanarayanaa T** &mdash; Department of Computer Science and Engineering, Rajalakshmi Institute of Technology, Chennai, India (`sathyanarayanaa.t.2023.cse@ritchennai.edu.in`)
* **Ashok M** &mdash; Department of Computer Science and Engineering, Rajalakshmi Institute of Technology, Chennai, India
* **Siddharth B** &mdash; Department of Computer Science and Engineering, Rajalakshmi Institute of Technology, Chennai, India
* **Sanjay S** &mdash; Department of Computer Science and Engineering, Rajalakshmi Institute of Technology, Chennai, India
* **Kumar Ramasamy** &mdash; Department of Computer Science and Engineering, Knowledge Institute of Technology, Salem, India

---

## Overview

This repository provides the replication suite, experimental configurations, synthetic mock survey data, simulation outputs, and artifact generation scripts for the study:

> **"Small-sample Likert surveys: a Monte Carlo benchmark and a case study on engineering students' deeptech venture commitment"**

The project investigates the finite-sample properties of hierarchical linear models, regularized interaction selection (Elastic Net with stability selection), and standard psychometric screening diagnostics across a 68-scenario Monte Carlo benchmark ($N = 50$ to $300$) paired with an empirical case study ($N = 183$).

---

## Abstract

Small-sample Likert surveys ($N = 50$ to $300$) are standard in engineering education and entrepreneurship research, where analysts frequently apply regression, interaction tests, and psychometric screens without formal pre-data collection power verification. Motivated by an empirical study evaluating undergraduate deeptech venture commitment, this paper conducts a 68,000-replication Monte Carlo simulation across 68 scenarios to benchmark statistical power, regularized interaction selection, and diagnostic screen sensitivity under measurement flaws. 

In our simulated environment, hierarchical regression achieves 80% power for dispositional block additions ($F$-test) at $n \approx 110$ ($0.927$ at $n = 150$), but a directional contrast between correlated exposure coefficients reaches only $0.079$ power at $n = 150$, requiring roughly 3,000 to 4,000 respondents for 80% power due to measurement error and variance absorption. In exploratory non-linear detection across 10 candidate pairs at comparable family-wise error rates ($\approx 0.03\text{--}0.04$), Elastic Net with stability selection recovers planted interactions at a $0.728$ rate at $n = 150$, outperforming Holm-corrected OLS ($0.163$). Furthermore, the heterotrait-monotrait ratio ($\text{HTMT} > 0.85$) misses severe cross-loadings in over 88% of replications, while parallel analysis over-flags valid, correlated constructs in 53% to 82% of replications. Under the null, Type I error rises with sample size ($0.050$ at $n = 100$ to $0.074$ at $n = 300$) due to residual confounding from noisy contextual items, but returns to nominal ($0.053$) with latent controls. Finally, composite survey leakage inflates explained variance by $29.4\times$ and yields a 100% false-positive rate. We provide practical guidelines, code, and computational benchmarks for small-sample survey analytics.

---

## Primary Empirical Findings

1. **Power Asymmetry Between Hierarchical Blocks and Parameter Contrasts:** Hierarchical block increments ($H_1$) and dominant linear predictors achieve conventional 80% power at modest sample sizes ($n \approx 110\text{--}140$; empirical power $0.927$ at $n = 150$). Conversely, directional contrasts ($H_2$) between correlated predictors attain only $0.079$ power at $n = 150$, requiring an estimated 3,000 to 4,000 respondents to achieve 80% power due to measurement attenuation and collinear variance absorption.
2. **Superiority of Regularized Stability Selection in Exploratory Spaces:** When screening across a 10-candidate exploratory interaction space at controlled family-wise error rates ($\alpha \approx 0.03\text{--}0.04$), Elastic Net combined with bootstrap stability selection ($\pi_{\text{sel}} \ge 0.70$) yields an interaction recovery rate of $0.728$ at $n = 150$, compared to $0.163$ for Holm-Bonferroni adjusted ordinary least squares.
3. **Diagnostic Blind Spots in Psychometric Validity Screens:** Standard diagnostic thresholds exhibit substantial limitations: $\text{HTMT} > 0.85$ fails to detect severe cross-loadings ($\lambda_{\text{cross}} = 0.50$) in over 88% of simulation replications. In contrast, Horn's parallel analysis inappropriately rejects valid, highly correlated constructs ($\phi = 0.70$) in 53% to 82% of replications.
4. **Residual Confounding Induced by Measurement Error:** In models where dispositional predictors covary with latent contextual factors, discrete Likert measurement error preserves residual variance, causing empirical Type I error to inflate from $0.050$ at $n = 100$ to $0.074$ at $n = 300$. Conditioning on perfectly observed latent scores recovers nominal Type I rates ($0.053$).
5. **Severity of Survey Composite Data Leakage:** Contaminating an independent predictor composite with items from the dependent variable inflates explained variance by a factor of $29.4\times$ (mean $\Delta R^2$ shifts from $0.0062$ to $0.1817$) and induces an empirical false-positive rate of 1.000 (100%) under a true null regime.

---

## Paper Artifacts and Mapping

All figures and tables presented in the manuscript are reproducible from the simulation outputs:

| Manuscript Identifier | Content Description | Target Output Path | Producing Script |
| :--- | :--- | :--- | :--- |
| **Figure 1** | Empirical statistical power curves across sample sizes ($H_1$ block test and $H_2$ parameter contrast) | `report/figures/figure2_power_curves.png` | `scripts/generate_paper_artifacts.py` |
| **Figure 2** | Calibrated empirical null distributions at $n = 183$ ($R = 5,000$) for $H_1$ and $H_2$ | `report/figures/figure_ext1a_h1_calibrated_null.png`, `figure_ext1b_h2_contrast_null.png` | `scripts/generate_extension_figures.py` |
| **Figure 3** | Interaction detection rates across sample sizes ($M2a$, $M2b$, $M3$) | `report/figures/figure3_interaction_detection.png` | `scripts/generate_paper_artifacts.py` |
| **Figure S1** | Data Generating Process diagnostics (Likert distributions, correlation matrix, response surfaces) | `report/figures/figure1_dgp_diagnostics.png` | `scripts/generate_paper_artifacts.py` |
| **Figure S2** | Interaction-null screening FWER across $Z0$–$Z5$ ($M2b$, $M2c$, $M3$) | `report/figures/figure_ext2_interaction_null_screening.png` | `scripts/generate_extension_figures.py` |
| **Figure S3** | M3 stability selection 15-term retention profiles ($Z0$ vs $Z5$) | `report/figures/figure_ext3_stability_selection_profiles.png` | `scripts/generate_extension_figures.py` |
| **Table 1 / S-Table 1** | Structural parameter definitions and data-generating specifications | `report/tables/table1_data_generating_parameters.{tex,csv}` | `scripts/generate_paper_artifacts.py` |
| **Table S3** | Simulator and pipeline numerical verification diagnostics | `report/tables/table2_verification_diagnostics.{tex,csv}` | `scripts/generate_paper_artifacts.py` |
| **Table 2** | Inferential power, parameter estimation, and out-of-sample metrics across sample sizes | `report/tables/table3_inferential_power.{tex,csv}` | `scripts/generate_paper_artifacts.py` |
| **Table 5** | Psychometric validity screening gate failure rates (HTMT and Parallel Analysis) | `report/tables/table4_psychometric_screens.{tex,csv}` | `scripts/run_gate_check.py` |
| **Table S4** | Quantitative impact of composite data leakage on inferential validity ($n = 150, R = 1,000$) | `report/tables/table5_data_leakage.{tex,csv}` | `src/leaky.py` |

### Empirical Case Study & Mock Data Scripts

* `data/synthetic_mock_survey.csv` — Synthetic $N = 183$ mock dataset reproducing the empirical covariance structure (generated by `scripts/generate_mock_survey.py`, containing no real student responses or identifiers).
* `scripts/analyze_survey.py` — Runs reliability ($\alpha$, $\omega$), Harman's test, parallel analysis, HTMT, hierarchical OLS ($M1$, HC3), Elastic Net stability selection ($M3$), clustering ICCs, demographic covariates, DEFF sensitivity, and item-overlap checks.
* `scripts/run_lavaan_sem.R` — Runnable R `lavaan` script for 36-item CFA and 28-item multi-indicator latent-variable SEM (MLR, bootstrap CIs via `semhelpinghands`, and ordinal WLSMV).

---

## Replication and Execution Instructions

### 1. Environment Setup

The codebase requires Python 3.11 or later. Package dependencies are managed via standard packaging standards and can be configured using `uv` or `pip`.

```bash
# Clone the repository
git clone https://github.com/Sathyanarayanaa-T/survey-mc-sim.git
cd survey-mc-sim

# Option A: Using uv (recommended)
uv sync

# Option B: Using standard pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

### 2. Immediate Reproduction of Paper Figures and Tables

The pre-computed 68,000-replication Parquet shards are located in `results/` ($43\text{ MB}$). All publication figures (300 DPI) and tables (LaTeX and CSV format) can be regenerated directly:

```bash
uv run python scripts/generate_paper_artifacts.py
```

Generated artifacts are written to `report/figures/` and `report/tables/`.

---

### 3. Full Monte Carlo Simulation Pipeline Execution

To execute the complete simulation across all 68 factorial scenarios ($R = 1,000$ replications per cell, totaling 68,000 simulation tasks) from scratch:

```bash
./scripts/run_simulation.sh
```

**Pipeline Implementation Details:**
* **Parallel Core Allocation:** Automatically determines available host CPU cores via `nproc --all` and assigns parallel workers while reserving system capacity.
* **Threadpool Contention Control:** Enforces single-threaded math kernels (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) to eliminate inter-worker CPU context thrashing.
* **Replication-Level Checkpointing:** Writes partitioned Parquet files incrementally. Interrupted runs resume from the exact replication count without data loss or duplicated computation.

---

### 4. Structural Validity Screen Audit (Table IV)

To execute the psychometric validity screening evaluation (evaluating HTMT, Horn's parallel analysis, and Harman's single-factor test across 500 replications per condition):

```bash
uv run python scripts/run_gate_check.py --reps 500
```

Detailed log outputs and screening failure rates are recorded in `reports/gate_check.txt`.

---

### 5. Tree-Based Estimator Benchmark (Section IV-G)

To run the representative Random Forest interaction detection benchmark described in Section IV-G ($n = 150, \psi = 0.08, R = 100\text{ replications}, B = 50\text{ null refits}$):

```bash
uv run python scripts/benchmark_rf.py --reps 100 --b-refits 50
```

---

### 6. Verification Test Suite

To verify numerical routines, psychometric indices, estimation models, and data integrity:

```bash
uv run pytest
```

---

## Repository Architecture

```text
survey-mc-sim/
├── config/
│   ├── scenarios.yaml               # Factorial scenario grid (68 conditions, sample sizes, loadings)
│   └── methods.yaml                 # Estimator specifications (M0, M1, M2a, M2b, M3) & parameters
├── src/
│   ├── __init__.py
│   ├── dgp.py                       # Factor-analytic DGP, Likert discretization, ceiling shift
│   ├── measurement.py               # Psychometrics: HTMT, Horn's Parallel Analysis, Harman screen
│   ├── oracle.py                    # Permutation-based oracle feature importance calculations
│   ├── harness.py                   # Nested cross-validation execution harness
│   ├── metrics.py                   # Performance evaluation metrics (power, Type I error, recovery)
│   ├── leaky.py                     # Leaky versus pure composite survey design demonstration
│   ├── run.py                       # Parallel batch execution engine with replication checkpointing
│   └── methods/
│       ├── __init__.py
│       ├── m0_baseline.py           # Training-fold mean null baseline estimator
│       ├── m1_hierarchical.py       # Hierarchical OLS with F-tests, individual t-tests, & H2 contrast
│       ├── m2_interaction.py        # M2a (Oracle interaction) & M2b (Holm-corrected exploratory OLS)
│       ├── m3_elasticnet.py         # ElasticNetCV with bootstrap stability selection (pi >= 0.70)
│       ├── m4_random_forest.py      # Random Forest estimator with out-of-bag hyperparameter tuning
│       └── residual_resampling.py   # Residual-resampling permutation test routine
├── scripts/
│   ├── generate_paper_artifacts.py  # Master script generating Figures 1-5 and Tables I-V
│   ├── run_simulation.sh            # Production batch runner for the 68,000-replication pipeline
│   ├── run_gate_check.py            # Reproduces Table IV psychometric screening evaluations
│   └── benchmark_rf.py              # Reproduces Section IV-G Random Forest benchmark
├── report/
│   ├── figures/                     # 300 DPI publication figures (figure1 through figure5)
│   └── tables/                      # Publication tables in LaTeX (.tex) and CSV format (table1-table5)
├── reports/
│   ├── gate_check.txt               # Raw execution log for psychometric gate checks
│   └── reliability_check.txt        # Empirical scale reliability assessments
├── results/                         # 68 Parquet result shards (43 MB) + leaky demonstration shard
├── tests/                           # Unit and integration test suite (31 tests)
├── pyproject.toml                   # Project metadata and dependency specifications
└── README.md                        # Documentation and replication instructions
```

---

## Citation

```bibtex
@misc{sathyanarayanaa2026evaluating,
  title        = {Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample {Likert} Surveys: A {Monte Carlo} Study Motivated by Deeptech-Commitment Research},
  author       = {Sathyanarayanaa, T. and Siddharth, B. and Sanjay, S. and Ashok, M. and Ramasamy, Kumar},
  year         = {2026},
  note         = {Manuscript under review},
  howpublished = {\url{https://github.com/sathyanarayanaa-t/survey-mc-sim}}
}
```

---

## License

This software and replication materials are distributed under the [MIT License](LICENSE).
