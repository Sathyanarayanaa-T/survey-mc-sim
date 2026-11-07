#!/usr/bin/env bash
# Production Monte Carlo Simulation Runner
# Paper: "Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys"
#
# Executes 68 scenarios x 1,000 replications = 68,000 tasks
# Features:
#   - Pinned single-threading to eliminate CPU thread contention
#   - Dynamic worker core auto-detection (nproc --all)
#   - High priority execution via nice -n 10
#   - System sleep/idle inhibition via systemd-inhibit
#   - Full replication-level resume (safe to interrupt and restart at any time)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Ensure directories exist
mkdir -p logs results report/figures report/tables reports

LOG_FILE="logs/simulation_master.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "================================================================================"
echo "STARTING MONTE CARLO SIMULATION PIPELINE (68 SCENARIOS, R = 1,000)"
echo "UTC Start Time: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "Repository:     $REPO_ROOT"
echo "Hardware:       $(lscpu 2>/dev/null | grep 'Model name' | sed 's/Model name:[ ]*//' || uname -m)"

# Auto-detect CPU worker threads (leaving 2 cores for OS responsiveness)
TOTAL_CORES=$(nproc --all 2>/dev/null || echo 4)
DEFAULT_JOBS=$(( TOTAL_CORES > 2 ? TOTAL_CORES - 2 : TOTAL_CORES ))
export N_JOBS="${N_JOBS:-$DEFAULT_JOBS}"
echo "Workers:        $N_JOBS parallel tasks (from $TOTAL_CORES detected cores)"
echo "================================================================================"

# Pin math threadpools to 1 thread per worker to prevent CPU thrashing
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

t_start=$(date +%s)

# Execute 68 scenarios with replication-level resume under nice and sleep inhibition
if command -v systemd-inhibit >/dev/null 2>&1; then
    systemd-inhibit --what=sleep:idle \
        --who="Monte Carlo Simulation" \
        --why="Running 68-scenario simulation batch" \
        --mode=block \
        nice -n 10 \
        uv run python -m src.run --n-jobs "$N_JOBS" --max-reps 1000
else
    nice -n 10 \
    uv run python -m src.run --n-jobs "$N_JOBS" --max-reps 1000
fi

# Run Leaky vs Pure Design demonstration
echo ""
echo "================================================================================"
echo "RUNNING LEAKY DESIGN DEMONSTRATION (TABLE V & FIGURE 4)"
echo "================================================================================"
uv run python -c "
from src.leaky import run_leaky_demonstration
from pathlib import Path
df_leaky, summary = run_leaky_demonstration(n=150, n_replications=1000, n_jobs=$N_JOBS, verbose=True)
Path('results/leaky_demonstration.parquet').parent.mkdir(parents=True, exist_ok=True)
df_leaky.to_parquet('results/leaky_demonstration.parquet')
print('Saved results/leaky_demonstration.parquet')
"

# Generate Paper Figures and Tables
echo ""
echo "================================================================================"
echo "GENERATING ALL PUBLICATION FIGURES & TABLES"
echo "================================================================================"
uv run python scripts/generate_paper_artifacts.py --results-dir results/ --out-dir report/

t_end=$(date +%s)
duration=$((t_end - t_start))

echo ""
echo "================================================================================"
echo "FULL SIMULATION & REPORTING COMPLETED SUCCESSFULLY in ${duration}s ($((duration / 60)) min)!"
echo "UTC Completion Time: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "================================================================================"

