# Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys: A Monte Carlo Study Motivated by Deeptech-Commitment Research

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**Authors:**  
* **Sathyanarayanaa T** — *Department of Computer Science and Engineering, Rajalakshmi Institute of Technology, Chennai, India* (`sathyanarayanaa.t.2023.cse@ritchennai.edu.in`)  
* **Siddharth B** — *Department of Computer Science and Engineering, Rajalakshmi Institute of Technology, Chennai, India* (`siddharth.b.2023.cse@ritchennai.edu.in`)  
* **Sanjay S** — *Department of Computer Science and Engineering, Rajalakshmi Institute of Technology, Chennai, India* (`sanjay.s.2023.cse@ritchennai.edu.in`)  
* **Ashok M** — *Department of Computer Science and Engineering, Rajalakshmi Institute of Technology, Chennai, India* (`ashok.m@ritchennai.edu.in`)  
* **Kumar Ramasamy** — *Professor, Department of Computer Science and Engineering, Knowledge Institute of Technology, Salem, India* (`rkumarnk@gmail.com`)

---

## 📖 Abstract

Small-sample Likert surveys ($N = 50$ to $300$) are standard in engineering education and entrepreneurship research, where analysts frequently apply regression, interaction tests, and psychometric screens without formal pre-data collection power verification. Motivated by an empirical study evaluating undergraduate deeptech venture commitment, this paper conducts a 68,000-replication Monte Carlo simulation across 68 scenarios to benchmark statistical power, regularized interaction selection, and diagnostic screen sensitivity under measurement flaws. 

In our simulated environment, hierarchical regression achieves 80% power for dispositional block additions ($F$-test) at $n \approx 110$ ($0.927$ at $n = 150$), but a directional contrast between correlated exposure coefficients reaches only $0.079$ power at $n = 150$, requiring roughly 3,000 to 4,000 respondents for 80% power due to measurement error and variance absorption. In exploratory non-linear detection across 10 candidate pairs at comparable family-wise error rates ($\approx 0.03\text{--}0.04$), Elastic Net with stability selection recovers planted interactions at a $0.728$ rate at $n = 150$, outperforming Holm-corrected OLS ($0.163$). Furthermore, the heterotrait-monotrait ratio ($\text{HTMT} > 0.85$) misses severe cross-loadings in over 88% of replications, while parallel analysis over-flags valid, correlated constructs in 53% to 82% of replications. Under the null, Type I error rises with sample size ($0.050$ at $n = 100$ to $0.074$ at $n = 300$) due to residual confounding from noisy contextual items, but returns to nominal ($0.053$) with latent controls. Finally, composite survey leakage inflates explained variance by $29.4\times$ and yields a 100% false-positive rate. We provide practical guidelines, code, and computational benchmarks for small-sample survey analytics.

---

## 🎯 Primary Empirical Findings

1. **Power Asymmetry Between Blocks and Contrasts:** While hierarchical block gains ($H_1$) and dominant individual coefficients achieve 80% power at $n \approx 110\text{--}140$, testing a directional contrast ($H_2$) between two correlated exposure predictors requires roughly 3,000 to 4,000 respondents to reach 80% power due to measurement attenuation and covariate variance absorption.
2. **Elastic Net for Interaction Recovery:** In a 10-candidate exploratory interaction space evaluated at comparable null error rates ($\approx 0.03\text{--}0.04$), Elastic Net with bootstrap stability selection ($\pi_{\text{sel}} \ge 0.70$) achieves a true positive rate of $0.728$ at $n = 150$, substantially outperforming exploratory Holm-corrected OLS ($0.163$).
3. **Diagnostic Blind Spots in Psychometric Screens:** Consistent with theoretical critiques of discriminant validity, $\text{HTMT} > 0.85$ misses severe cross-loadings ($0.50$) in over 88% of replications, while Horn's parallel analysis over-rejects valid, highly correlated constructs in 53% to 82% of replications.
4. **Residual Confounding Under Null Regimes:** When dispositional predictors depend on latent contextual factors, measurement error in contextual survey items induces residual confounding, elevating empirical Type I error from $0.050$ at $n = 100$ to $0.074$ at $n = 300$. Conditioning on perfectly measured latent controls restores Type I error strictly to nominal ($0.053$).
5. **Quantified Cost of Survey Data Leakage:** Contaminating an independent predictor composite with outcome items inflates explained variance by $29.4\times$ ($0.0062 \to 0.1817$) and induces a 100% false-positive rejection of a true null.

---

## 🗺️ Paper Figures and Tables Mapping

Every figure and table from the published paper is directly reproducible via `scripts/generate_paper_artifacts.py`:

| Paper ID | Description | Generated File Path | Script Source |
| :--- | :--- | :--- | :--- |
| **Figure 1** | DGP Validation Diagnostics (Likert ceiling, correlation matrix, 3D response surfaces) | `report/figures/figure1_dgp_diagnostics.png` | `scripts/generate_paper_artifacts.py` |
| **Figure 2** | Empirical Statistical Power Curves Across Sample Sizes ($H_1$ & $H_2$, $N \in \{50, 100, 150, 300\}$) | `report/figures/figure2_power_curves.png` | `scripts/generate_paper_artifacts.py` |
| **Figure 3** | Non-Linear Interaction Detection TPR/FPR for M2a, M2b, and M3 ($\psi = 0.08$) | `report/figures/figure3_interaction_detection.png` | `scripts/generate_paper_artifacts.py` |
| **Figure 4** | Survey Composite Data Leakage under $H_1$-Null (Panels A & B: $\Delta R^2$ and FPR) | `report/figures/figure4_data_leakage.png` | `scripts/generate_paper_artifacts.py` |
| **Figure 5** | Sensitivity Analysis Heatmap across 3 representative stress conditions ($n = 150$) | `report/figures/figure5_sensitivity_heatmap.png` | `scripts/generate_paper_artifacts.py` |
| **Table I** | Data-Generating Parameter Settings | `report/tables/table1_data_generating_parameters.{tex,csv}` | `scripts/generate_paper_artifacts.py` |
| **Table II** | Simulator and Pipeline Verification Diagnostics | `report/tables/table2_verification_diagnostics.{tex,csv}` | `scripts/generate_paper_artifacts.py` |
| **Table III** | Inferential Performance & Empirical Power Across Sample Sizes ($R=1,000$ reps/cell) | `report/tables/table3_inferential_power.{tex,csv}` | `scripts/generate_paper_artifacts.py` |
| **Table IV** | Psychometric Validity Screens Across 500 Replications per Cell | `report/tables/table4_psychometric_screens.{tex,csv}` | `scripts/run_gate_check.py` / `reports/gate_check.txt` |
| **Table V** | Impact of Composite Data Leakage on Inferential Validity ($n = 150, R = 1,000$) | `report/tables/table5_data_leakage.{tex,csv}` | `src/leaky.py` |

---

## 🚀 Getting Started & Reproduction

### Prerequisites
* Python 3.11 or higher
* [`uv`](https://github.com/astral-sh/uv) (recommended for 10x faster execution) or standard `pip`

```bash
# Clone the repository
git clone https://github.com/sathyanarayanaa-t/survey-mc-sim.git
cd survey-mc-sim

# Install dependencies using uv (creates virtual environment automatically)
uv sync
```

*(Alternatively with standard pip: `pip install -e .`)*

---

### 1. Regenerate All Paper Figures & Tables (Takes ~5 Seconds)
The pre-computed 68,000-replication Parquet shards are included in `results/`. You can reproduce all 5 publication figures and 5 LaTeX/CSV tables instantly:

```bash
uv run python scripts/generate_paper_artifacts.py
```

The output figures will appear in `report/figures/` (300 DPI) and tables in `report/tables/` (`.tex` and `.csv`).

---

### 2. Re-Run the 68,000-Replication Simulation from Scratch
To execute the full Monte Carlo simulation across all 68 scenarios (68,000 tasks):

```bash
./scripts/run_simulation.sh
```

**Features of the runner:**
* **Auto-Core Detection:** Automatically detects available physical/logical CPU cores via `nproc --all` and parallelizes worker processes.
* **CPU Contention Elimination:** Pins OpenMP, MKL, OpenBLAS, and NumExpr threadpools to 1 thread per worker to eliminate thread thrashing.
* **Replication-Level Resume:** Writes Parquet chunks safely. If interrupted, restarting resumes from the exact replication count without redundant compute.

---

### 3. Run Psychometric Validity Screen Audit (Table IV)
To evaluate HTMT, Horn's Parallel Analysis, and Harman's single-factor test across 500 replications:

```bash
uv run python scripts/run_gate_check.py --reps 500
```
Outputs audit diagnostics to `reports/gate_check.txt`.

---

### 4. Run Random Forest Benchmark (Section IV-G)
To run the representative Random Forest benchmark ($n = 150, \psi = 0.08, R = 100, B = 50$ refits) described in Section IV-G:

```bash
uv run python scripts/benchmark_rf.py --reps 100 --b-refits 50
```

---

### 5. Run the Verification Test Suite
Execute the unit and statistical property tests:

```bash
uv run pytest
```

---

## 📁 Repository Structure

```text
small-sample-survey-simulation/
├── config/
│   ├── scenarios.yaml       # Factorial scenario definitions (68 conditions, sample sizes, loadings)
│   └── methods.yaml         # Estimator specifications (M0, M1, M2a, M2b, M3) & CV parameters
├── src/
│   ├── __init__.py
│   ├── dgp.py               # 7 latent constructs, Likert discretization, ceiling offset (+0.3)
│   ├── measurement.py       # Psychometrics: HTMT, Horn's Parallel Analysis, Lindell-Whitney, Harman
│   ├── oracle.py            # Permutation-based oracle feature importance calculation
│   ├── harness.py           # Strict nested CV harness (zero data leakage)
│   ├── metrics.py           # Evaluation metrics: OOS R2, Type I error, Top-k recovery, Kendall tau
│   ├── leaky.py             # Leaky vs Pure survey composite design demonstration
│   ├── run.py               # Batch runner with joblib parallelism, Parquet sharding & resume
│   └── methods/
│       ├── __init__.py
│       ├── m0_baseline.py       # Training-fold mean null baseline
│       ├── m1_hierarchical.py   # Hierarchical OLS with Block 1/2 F-test, t-test, & H2 contrast
│       ├── m2_interaction.py    # M2a (Oracle interaction) & M2b (Holm 10-pair exploratory OLS)
│       ├── m3_elasticnet.py     # ElasticNetCV + 100-bootstrap stability selection
│       ├── m4_random_forest.py  # Random Forest with OOB R2 tuning (Section IV-G benchmark)
│       └── residual_resampling.py # Residual-resampling permutation test
├── scripts/
│   ├── generate_paper_artifacts.py  # Master script producing Figures 1–5 and Tables I–V
│   ├── run_simulation.sh            # Production shell runner for the 68,000-replication suite
│   ├── run_gate_check.py            # Evaluates Table IV psychometric screening gates
│   └── benchmark_rf.py              # Section IV-G representative Random Forest benchmark
├── report/
│   ├── figures/             # 300 DPI publication figures (figure1 through figure5)
│   └── tables/              # Academic LaTeX (.tex) and CSV tables (table1 through table5)
├── reports/
│   ├── gate_check.txt       # Raw audit log for Table IV
│   └── reliability_check.txt # Scale reliability estimates (McDonald's omega & Cronbach's alpha)
├── results/                 # 68 completed Parquet shards (43 MB) + leaky demonstration
├── tests/                   # Pytest verification suite
├── pyproject.toml           # Project dependencies & tool configurations
└── README.md                # Comprehensive documentation & reproduction guide
```

---

## 📜 Citation

If you find this codebase or methodology helpful in your research, please cite:

```bibtex
@article{sathyanarayanaa2026evaluating,
  title={Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys: A Monte Carlo Study Motivated by Deeptech-Commitment Research},
  author={Sathyanarayanaa, T and Siddharth, B and Sanjay, S and Ashok, M and Ramasamy, Kumar},
  journal={Preprint},
  year={2026}
}
```

---

## ⚖️ License
This project is open-source and licensed under the [MIT License](LICENSE).

