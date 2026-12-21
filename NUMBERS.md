# Surviving Paper Numbers (Computed Directly from Saved Outputs)

All values below are computed directly from saved files in `results/`, `reports/gate_check.txt`, or a single deterministic simulation run (`n=10000, seed=42`) for McDonald's omega. Interaction-screening outputs (`M2a`, `M2b`, `M2c`, `M3`, `RF`, `Z0–Z5`) are excluded.

## 1. Saved Scenario Runs and Replications

- Total saved Parquet files in `results/`: **73**

| Group | File Count | Rows (Replications) per File | Total Rows | Source Pattern |
| :--- | ---: | ---: | ---: | :--- |
| `base_*` | 20 | 1000 | 20,000 | `results/base_*.parquet` |
| `h1_null_*` | 4 | 1000 | 4,000 | `results/h1_null_*.parquet` |
| `h2_null_*` | 4 | 1000 | 4,000 | `results/h2_null_*.parquet` |
| `sens_*` | 40 | 1000 | 40,000 | `results/sens_*.parquet` |
| `ext_a1_*` | 4 | 5000 | 20,000 | `results/ext_a1_*.parquet` |
| `leaky_demonstration` | 1 | 500 | 500 | `results/leaky_demonstration.parquet` |

## 2. Block / Contrast Power and Null Rates (`base_*`, `h1_null_*`, `h2_null_*`)

| Scenario | n | R | Metric | Column | Value | MCSE | Source File |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | :--- |
| Base linear (psi=0) | 50 | 1000 | h1_f_hit | `h1_f_hit` | 0.414 | ±0.016 | `results/base_n50_none.parquet` |
| Base linear (psi=0) | 50 | 1000 | h1_t_hit | `h1_t_hit` | 0.281 | ±0.014 | `results/base_n50_none.parquet` |
| Base linear (psi=0) | 50 | 1000 | h2_hit | `h2_hit` | 0.039 | ±0.006 | `results/base_n50_none.parquet` |
| Base linear (psi=0) | 50 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0980 | ±0.0022 | `results/base_n50_none.parquet` |
| Base linear (psi=0) | 100 | 1000 | h1_f_hit | `h1_f_hit` | 0.772 | ±0.013 | `results/base_n100_none.parquet` |
| Base linear (psi=0) | 100 | 1000 | h1_t_hit | `h1_t_hit` | 0.584 | ±0.016 | `results/base_n100_none.parquet` |
| Base linear (psi=0) | 100 | 1000 | h2_hit | `h2_hit` | 0.052 | ±0.007 | `results/base_n100_none.parquet` |
| Base linear (psi=0) | 100 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0852 | ±0.0014 | `results/base_n100_none.parquet` |
| Base linear (psi=0) | 150 | 1000 | h1_f_hit | `h1_f_hit` | 0.927 | ±0.008 | `results/base_n150_none.parquet` |
| Base linear (psi=0) | 150 | 1000 | h1_t_hit | `h1_t_hit` | 0.835 | ±0.012 | `results/base_n150_none.parquet` |
| Base linear (psi=0) | 150 | 1000 | h2_hit | `h2_hit` | 0.079 | ±0.009 | `results/base_n150_none.parquet` |
| Base linear (psi=0) | 150 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0838 | ±0.0012 | `results/base_n150_none.parquet` |
| Base linear (psi=0) | 300 | 1000 | h1_f_hit | `h1_f_hit` | 0.998 | ±0.001 | `results/base_n300_none.parquet` |
| Base linear (psi=0) | 300 | 1000 | h1_t_hit | `h1_t_hit` | 0.985 | ±0.004 | `results/base_n300_none.parquet` |
| Base linear (psi=0) | 300 | 1000 | h2_hit | `h2_hit` | 0.139 | ±0.011 | `results/base_n300_none.parquet` |
| Base linear (psi=0) | 300 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0815 | ±0.0009 | `results/base_n300_none.parquet` |
| Planted interaction (psi=0.08) | 50 | 1000 | h1_f_hit | `h1_f_hit` | 0.293 | ±0.014 | `results/base_n50_inter_med.parquet` |
| Planted interaction (psi=0.08) | 50 | 1000 | h2_hit | `h2_hit` | 0.026 | ±0.005 | `results/base_n50_inter_med.parquet` |
| Planted interaction (psi=0.08) | 50 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0820 | ±0.0019 | `results/base_n50_inter_med.parquet` |
| Planted interaction (psi=0.08) | 100 | 1000 | h1_f_hit | `h1_f_hit` | 0.628 | ±0.015 | `results/base_n100_inter_med.parquet` |
| Planted interaction (psi=0.08) | 100 | 1000 | h2_hit | `h2_hit` | 0.045 | ±0.007 | `results/base_n100_inter_med.parquet` |
| Planted interaction (psi=0.08) | 100 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0726 | ±0.0014 | `results/base_n100_inter_med.parquet` |
| Planted interaction (psi=0.08) | 150 | 1000 | h1_f_hit | `h1_f_hit` | 0.791 | ±0.013 | `results/base_n150_inter_med.parquet` |
| Planted interaction (psi=0.08) | 150 | 1000 | h2_hit | `h2_hit` | 0.060 | ±0.008 | `results/base_n150_inter_med.parquet` |
| Planted interaction (psi=0.08) | 150 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0637 | ±0.0011 | `results/base_n150_inter_med.parquet` |
| Planted interaction (psi=0.08) | 300 | 1000 | h1_f_hit | `h1_f_hit` | 0.981 | ±0.004 | `results/base_n300_inter_med.parquet` |
| Planted interaction (psi=0.08) | 300 | 1000 | h2_hit | `h2_hit` | 0.095 | ±0.009 | `results/base_n300_inter_med.parquet` |
| Planted interaction (psi=0.08) | 300 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0603 | ±0.0008 | `results/base_n300_inter_med.parquet` |
| Planted threshold (psi=0.08) | 50 | 1000 | h1_f_hit | `h1_f_hit` | 0.299 | ±0.014 | `results/base_n50_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 50 | 1000 | h2_hit | `h2_hit` | 0.023 | ±0.005 | `results/base_n50_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 50 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0841 | ±0.0020 | `results/base_n50_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 100 | 1000 | h1_f_hit | `h1_f_hit` | 0.607 | ±0.015 | `results/base_n100_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 100 | 1000 | h2_hit | `h2_hit` | 0.062 | ±0.008 | `results/base_n100_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 100 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0735 | ±0.0014 | `results/base_n100_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 150 | 1000 | h1_f_hit | `h1_f_hit` | 0.808 | ±0.012 | `results/base_n150_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 150 | 1000 | h2_hit | `h2_hit` | 0.075 | ±0.008 | `results/base_n150_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 150 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0682 | ±0.0012 | `results/base_n150_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 300 | 1000 | h1_f_hit | `h1_f_hit` | 0.991 | ±0.003 | `results/base_n300_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 300 | 1000 | h2_hit | `h2_hit` | 0.100 | ±0.009 | `results/base_n300_thresh_med.parquet` |
| Planted threshold (psi=0.08) | 300 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0671 | ±0.0008 | `results/base_n300_thresh_med.parquet` |
| H1-null | 50 | 1000 | h1_f_hit | `h1_f_hit` | 0.051 | ±0.007 | `results/h1_null_n50.parquet` |
| H1-null | 50 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0336 | ±0.0010 | `results/h1_null_n50.parquet` |
| H2-null | 50 | 1000 | h2_hit | `h2_hit` | 0.016 | ±0.004 | `results/h2_null_n50.parquet` |
| H1-null | 100 | 1000 | h1_f_hit | `h1_f_hit` | 0.050 | ±0.007 | `results/h1_null_n100.parquet` |
| H1-null | 100 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0158 | ±0.0005 | `results/h1_null_n100.parquet` |
| H2-null | 100 | 1000 | h2_hit | `h2_hit` | 0.019 | ±0.004 | `results/h2_null_n100.parquet` |
| H1-null | 150 | 1000 | h1_f_hit | `h1_f_hit` | 0.071 | ±0.008 | `results/h1_null_n150.parquet` |
| H1-null | 150 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0112 | ±0.0003 | `results/h1_null_n150.parquet` |
| H2-null | 150 | 1000 | h2_hit | `h2_hit` | 0.028 | ±0.005 | `results/h2_null_n150.parquet` |
| H1-null | 300 | 1000 | h1_f_hit | `h1_f_hit` | 0.074 | ±0.008 | `results/h1_null_n300.parquet` |
| H1-null | 300 | 1000 | delta_r2 (mean) | `delta_r2` | 0.0058 | ±0.0002 | `results/h1_null_n300.parquet` |
| H2-null | 300 | 1000 | h2_hit | `h2_hit` | 0.030 | ±0.005 | `results/h2_null_n300.parquet` |

## 3. Calibrated Empirical Nulls (`results/ext_a1_*`, n = 183)

| Scenario | R | Metric | Column | Value | MCSE | Source File |
| :--- | ---: | :--- | :--- | ---: | ---: | :--- |
| H1 Null (Base DGP) | 5000 | h1_rejected | `h1_rejected` | 0.0702 | ±0.0036 | `results/ext_a1_h1_null_base_n183.parquet` |
| H1 Null (Base DGP) | 5000 | h1_p_le_018 | `h1_p_le_018` | 0.0300 | ±0.0024 | `results/ext_a1_h1_null_base_n183.parquet` |
| H1 Null (Survey-Calibrated) | 5000 | h1_rejected | `h1_rejected` | 0.0686 | ±0.0036 | `results/ext_a1_h1_null_survey_n183.parquet` |
| H1 Null (Survey-Calibrated) | 5000 | h1_p_le_018 | `h1_p_le_018` | 0.0246 | ±0.0022 | `results/ext_a1_h1_null_survey_n183.parquet` |
| H2 Null (Base DGP) | 5000 | h2_rejected | `h2_rejected` | 0.0502 | ±0.0031 | `results/ext_a1_h2_null_base_n183.parquet` |
| H2 Null (Base DGP) | 5000 | h2_contrast_ge_survey | `h2_contrast_ge_survey` | 0.0184 | ±0.0019 | `results/ext_a1_h2_null_base_n183.parquet` |
| H2 Null (Survey-Calibrated) | 5000 | h2_rejected | `h2_rejected` | 0.0460 | ±0.0030 | `results/ext_a1_h2_null_survey_n183.parquet` |
| H2 Null (Survey-Calibrated) | 5000 | h2_contrast_ge_survey | `h2_contrast_ge_survey` | 0.0176 | ±0.0019 | `results/ext_a1_h2_null_survey_n183.parquet` |

## 4. Psychometric Validity Screens (`reports/gate_check.txt` & `results/sens_acquiescence_*`)

| Scenario | n | Pair / Method | Mean HTMT | HTMT > 0.85 | PA < 2 factors | Source |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| base_none | 100 | A-i / B-i | 0.4047 | 0.0% (± 0.0%) | 2.0% (± 0.6%) | `reports/gate_check.txt` |
| base_none | 100 | A-ii / B-ii | 0.3991 | 0.0% (± 0.0%) | 8.4% (± 1.2%) | `reports/gate_check.txt` |
| base_none | 100 | C / G | 0.5092 | 0.0% (± 0.0%) | 34.0% (± 2.1%) | `reports/gate_check.txt` |
| base_none | 150 | A-i / B-i | 0.4071 | 0.0% (± 0.0%) | 0.6% (± 0.3%) | `reports/gate_check.txt` |
| base_none | 150 | A-ii / B-ii | 0.3914 | 0.0% (± 0.0%) | 1.2% (± 0.5%) | `reports/gate_check.txt` |
| base_none | 150 | C / G | 0.5047 | 0.0% (± 0.0%) | 14.6% (± 1.6%) | `reports/gate_check.txt` |
| cross_loading 0.3 | 100 | A-i / B-i | 0.6684 | 0.6% (± 0.3%) | 70.4% (± 2.0%) | `reports/gate_check.txt` |
| cross_loading 0.3 | 100 | A-ii / B-ii | 0.6631 | 0.2% (± 0.2%) | 86.4% (± 1.5%) | `reports/gate_check.txt` |
| cross_loading 0.3 | 100 | C / G | 0.5092 | 0.0% (± 0.0%) | 34.0% (± 2.1%) | `reports/gate_check.txt` |
| cross_loading 0.3 | 150 | A-i / B-i | 0.6737 | 0.0% (± 0.0%) | 59.8% (± 2.2%) | `reports/gate_check.txt` |
| cross_loading 0.3 | 150 | A-ii / B-ii | 0.6653 | 0.0% (± 0.0%) | 79.4% (± 1.8%) | `reports/gate_check.txt` |
| cross_loading 0.3 | 150 | C / G | 0.5047 | 0.0% (± 0.0%) | 14.6% (± 1.6%) | `reports/gate_check.txt` |
| cross_loading 0.5 | 100 | A-i / B-i | 0.7711 | 10.4% (± 1.4%) | 97.2% (± 0.7%) | `reports/gate_check.txt` |
| cross_loading 0.5 | 100 | A-ii / B-ii | 0.7690 | 11.6% (± 1.4%) | 99.0% (± 0.4%) | `reports/gate_check.txt` |
| cross_loading 0.5 | 100 | C / G | 0.5092 | 0.0% (± 0.0%) | 34.0% (± 2.1%) | `reports/gate_check.txt` |
| cross_loading 0.5 | 150 | A-i / B-i | 0.7760 | 8.8% (± 1.3%) | 98.2% (± 0.6%) | `reports/gate_check.txt` |
| cross_loading 0.5 | 150 | A-ii / B-ii | 0.7706 | 6.6% (± 1.1%) | 99.8% (± 0.2%) | `reports/gate_check.txt` |
| cross_loading 0.5 | 150 | C / G | 0.5047 | 0.0% (± 0.0%) | 14.6% (± 1.6%) | `reports/gate_check.txt` |
| contaminated kappa 0.4 | 100 | A-i / B-i | 0.4047 | 0.0% (± 0.0%) | 2.0% (± 0.6%) | `reports/gate_check.txt` |
| contaminated kappa 0.4 | 100 | A-ii / B-ii | 0.3991 | 0.0% (± 0.0%) | 8.4% (± 1.2%) | `reports/gate_check.txt` |
| contaminated kappa 0.4 | 100 | C / G | 0.7388 | 4.4% (± 0.9%) | 97.6% (± 0.7%) | `reports/gate_check.txt` |
| contaminated kappa 0.4 | 150 | A-i / B-i | 0.4071 | 0.0% (± 0.0%) | 0.6% (± 0.3%) | `reports/gate_check.txt` |
| contaminated kappa 0.4 | 150 | A-ii / B-ii | 0.3914 | 0.0% (± 0.0%) | 1.2% (± 0.5%) | `reports/gate_check.txt` |
| contaminated kappa 0.4 | 150 | C / G | 0.7379 | 3.0% (± 0.8%) | 98.0% (± 0.6%) | `reports/gate_check.txt` |
| high_latent_corr | 100 | A-i / B-i | 0.6493 | 0.4% (± 0.3%) | 62.8% (± 2.2%) | `reports/gate_check.txt` |
| high_latent_corr | 100 | A-ii / B-ii | 0.6440 | 1.4% (± 0.5%) | 81.8% (± 1.7%) | `reports/gate_check.txt` |
| high_latent_corr | 100 | C / G | 0.5090 | 0.0% (± 0.0%) | 32.8% (± 2.1%) | `reports/gate_check.txt` |
| high_latent_corr | 150 | A-i / B-i | 0.6518 | 0.0% (± 0.0%) | 53.2% (± 2.2%) | `reports/gate_check.txt` |
| high_latent_corr | 150 | A-ii / B-ii | 0.6405 | 0.2% (± 0.2%) | 73.0% (± 2.0%) | `reports/gate_check.txt` |
| high_latent_corr | 150 | C / G | 0.5051 | 0.0% (± 0.0%) | 16.2% (± 1.6%) | `reports/gate_check.txt` |
| Acquiescence (gamma=0.30) | 100 | Harman (>50%) | - | 0.0% | - | `results/sens_acquiescence_n100_none.parquet` (`harman_first_factor_share`) |
| Acquiescence (gamma=0.30) | 150 | Harman (>50%) | - | 0.0% | - | `results/sens_acquiescence_n150_none.parquet` (`harman_first_factor_share`) |

## 5. Composite Data Leakage (`results/leaky_demonstration.parquet`)

- Replications saved in `results/leaky_demonstration.parquet`: **R = 500** (Note: manuscript Table S4 states `R = 1,000, MCSE = 0.007`; saved shard has `R = 500`).
- Correct design: `delta_r2_correct` mean = **0.0062** (`0.00618`), `significant_correct` FPR = **0.054** (±0.010)
- Leaky design: `delta_r2_leaky` mean = **0.1817**, `significant_leaky` FPR = **1.000** (±0.000)
- Inflation ratio (`delta_r2_leaky / delta_r2_correct`): **29.4x**

## 6. Three Worst Stress Conditions at n = 150 (`results/sens_*_n150_none.parquet` vs `results/base_n150_none.parquet`)

| Rank | Scenario File | Delta H1 Power (`h1_f_hit`) | Delta H2 Power (`h2_hit`) | Delta A_tech Bias (`bias_score_A_tech`) |
| ---: | :--- | ---: | ---: | ---: |
| 1 | `results/sens_cross_loading_0p5_n150_none.parquet` | -0.614 | +0.028 | -0.109 |
| 2 | `results/sens_cross_loading_n150_none.parquet` | -0.349 | +0.005 | -0.067 |
| 3 | `results/sens_r2_low_n150_none.parquet` | -0.262 | -0.027 | -0.059 |

## 7. Pipeline Verification & McDonald's Omega (One-Factor PAF)

- One-factor PAF McDonald's omega (`n = 10,000, seed = 42`): **0.767 to 0.835**
  - `A_tech`: 0.804
  - `A_mkt`: 0.774
  - `B_i`: 0.807
  - `B_ii`: 0.771
  - `B_iii`: 0.835
  - `C`: 0.768
  - `G`: 0.767

Table II (`report/tables/table2_verification_diagnostics.csv`, M2/M3 rows removed):

- Negative control, H1 F-test Type I (R = 300, noise outcome): **0.033**
- Positive control, H1 power at n = 300 (linear signal): **1.000**
- Out-of-sample R2 under shuffled test outcomes: **-0.276 (<= 0.00)**
- McDonald's omega across simulated sub-constructs (1-factor PAF): **0.767 to 0.835**
