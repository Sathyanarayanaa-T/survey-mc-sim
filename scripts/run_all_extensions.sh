#!/usr/bin/env bash
# Master Reproducibility Script for Simulation Extensions
# Paper: "Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys"
#
# Reproduces from seeds:
#   1. Part A1: Calibrated p-values for H1 & H2 (n=183, R=5,000, 2 DGPs)
#   2. Part A2 & A3: Interaction screening nulls N0-N5 and M&B bound check (n in {150, 183}, R=1,000)
#   3. Part A4: Optional extensions (Clustered null and complementary pairs)
#   4. Publication Extension Figures & Tables
#   5. Baseline invariance verification check

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Ensure directories exist
mkdir -p logs results report/figures report/tables

LOG_FILE="logs/extensions_master.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "================================================================================"
echo "STARTING SIMULATION EXTENSIONS PIPELINE"
echo "UTC Start Time: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "Repository:     $REPO_ROOT"
echo "Commit:         $(git rev-parse HEAD 2>/dev/null || echo 'unknown')"

TOTAL_CORES=$(nproc --all 2>/dev/null || echo 4)
DEFAULT_JOBS=$(( TOTAL_CORES > 2 ? TOTAL_CORES - 2 : TOTAL_CORES ))
export N_JOBS="${N_JOBS:-$DEFAULT_JOBS}"
echo "Workers:        $N_JOBS parallel tasks (from $TOTAL_CORES detected cores)"
echo "================================================================================"

# Pinned threadpools to prevent worker CPU contention
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

t_start=$(date +%s)

# Run simulation extensions (Parts A1, A2, A3, A4) with unbuffered output
.venv/bin/python -u scripts/run_extensions.py --n-jobs "$N_JOBS"

# Generate extension figures
.venv/bin/python scripts/generate_extension_figures.py --dpi 300

# Verification: Confirm baseline paper artifacts and tests still match
echo ""
echo "================================================================================"
echo "VERIFICATION: CONFIRMING BASELINE ENVIRONMENT & TESTS"
echo "================================================================================"
.venv/bin/pytest tests/test_methods.py -q
.venv/bin/pytest tests/test_paper_artifacts.py -q

t_end=$(date +%s)
duration=$((t_end - t_start))

echo ""
echo "================================================================================"
echo "ALL SIMULATION EXTENSIONS COMPLETED SUCCESSFULLY in ${duration}s ($((duration / 60)) min)!"
echo "UTC Completion Time: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "================================================================================"
