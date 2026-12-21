#!/usr/bin/env Rscript
# Runnable lavaan CFA (36-item) and Latent-Variable SEM (28-item) script
# Matches Supplemental Online Material Section S6.2 and Main Manuscript Section 4.2.

suppressPackageStartupMessages({
  library(lavaan)
})

args <- commandArgs(trailingOnly = TRUE)
data_path <- if (length(args) >= 1) args[1] else "data/synthetic_mock_survey.csv"

cat("Loading survey data from:", data_path, "\n")
survey_data <- read.csv(data_path)

# -----------------------------------------------------------------------------
# 1. 36-Item 8-Factor Confirmatory Factor Analysis (CFA; Section 4.2.1)
# -----------------------------------------------------------------------------
cfa_model <- '
  Bi    =~ Bi1 + Bi2 + Bi3 + Bi4 + Bi5
  Bii   =~ Bii1 + Bii2 + Bii3 + Bii4
  Biii  =~ Biii1 + Biii2 + Biii3 + Biii4 + Biii5 + Biii6
  Atech =~ Atech1 + Atech2 + Atech3 + Atech4 + Atech5
  Amkt  =~ Amkt1 + Amkt2 + Amkt3 + Amkt4
  C     =~ C1 + C2 + C3 + C4
  G     =~ G1 + G2 + G3 + G4
  M     =~ M1 + M2 + M3 + M4
'

cat("\n=== 36-Item 8-Factor CFA (MLR) ===\n")
cfa_mlr <- cfa(cfa_model, data = survey_data, estimator = "MLR", std.lv = TRUE)
print(fitMeasures(cfa_mlr, c("chisq.scaled", "df.scaled", "pvalue.scaled",
                             "cfi.robust", "rmsea.robust", "rmsea.ci.lower.robust",
                             "rmsea.ci.upper.robust", "srmr")))

cat("\n=== 36-Item 8-Factor CFA (Ordinal WLSMV) ===\n")
cfa_wlsmv <- cfa(cfa_model, data = survey_data, estimator = "WLSMV", ordered = TRUE, std.lv = TRUE)
print(fitMeasures(cfa_wlsmv, c("chisq.scaled", "df.scaled", "pvalue.scaled",
                               "cfi.robust", "rmsea.robust", "srmr")))

# -----------------------------------------------------------------------------
# 2. 28-Item Multi-Indicator Latent-Variable SEM (Section S6.2 & Table 7)
# -----------------------------------------------------------------------------
meas <- '
  Bi    =~ Bi1 + Bi2 + Bi3 + Bi4 + Bi5
  Bii   =~ Bii1 + Bii2 + Bii3 + Bii4
  Biii  =~ Biii1 + Biii2 + Biii3 + Biii4 + Biii5 + Biii6
  Atech =~ Atech1 + Atech2 + Atech3 + Atech4 + Atech5
  Amkt  =~ Amkt1 + Amkt2 + Amkt3 + Amkt4
  C     =~ C1 + C2 + C3 + C4
'

s_full <- '
  C ~ b1*Bi + b2*Bii + b3*Biii + b4*Atech + b5*Amkt
  d := b1 - b2
'

s_restr <- '
  C ~ b1*Bi + b2*Bii + b3*Biii
  d := b1 - b2
'

cat("\n=== 28-Item Latent SEM (MLR) ===\n")
f1 <- sem(paste(meas, s_full, sep = "\n"), data = survey_data, estimator = "MLR", std.lv = TRUE)
f0 <- sem(paste(meas, s_restr, sep = "\n"), data = survey_data, estimator = "MLR", std.lv = TRUE)

cat("\nSatorra-Bentler scaled LRT (2-df H1 block):\n")
print(lavTestLRT(f0, f1))

cat("\nRobust measurement/model fit indices (MLR):\n")
print(fitMeasures(f1, c("chisq.scaled", "df.scaled", "pvalue.scaled",
                        "cfi.robust", "rmsea.robust", "rmsea.ci.lower.robust",
                        "rmsea.ci.upper.robust", "srmr")))
print(standardizedSolution(f1)[standardizedSolution(f1)$op %in% c("~", ":="), ])

if (requireNamespace("semhelpinghands", quietly = TRUE)) {
  cat("\n=== ML Nonparametric Bootstrap CIs (B = 1,000) ===\n")
  set.seed(42)
  f1_boot <- sem(paste(meas, s_full, sep = "\n"), data = survey_data,
                 estimator = "ML", std.lv = TRUE, se = "bootstrap", bootstrap = 1000)
  ss_b <- semhelpinghands::standardizedSolution_boot_ci(f1_boot)
  print(ss_b[ss_b$op %in% c("~", ":="), ])
} else {
  cat("\n[Note] Package 'semhelpinghands' not installed; skipping bootstrap CI table.\n")
}

cat("\n=== Ordinal Indicator Robustness Check (WLSMV) ===\n")
f1_wlsmv <- sem(paste(meas, s_full, sep = "\n"), data = survey_data,
                estimator = "WLSMV", ordered = TRUE, std.lv = TRUE)
f0_wlsmv <- sem(paste(meas, s_restr, sep = "\n"), data = survey_data,
                estimator = "WLSMV", ordered = TRUE, std.lv = TRUE)
print(lavTestLRT(f0_wlsmv, f1_wlsmv))
print(fitMeasures(f1_wlsmv, c("chisq.scaled", "df.scaled", "pvalue.scaled",
                              "cfi.robust", "rmsea.robust", "srmr")))
print(standardizedSolution(f1_wlsmv)[standardizedSolution(f1_wlsmv)$op %in% c("~", ":="), ])
