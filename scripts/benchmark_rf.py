#!/usr/bin/env python3
"""Random Forest Benchmark Runner (Paper Section IV-G).

Paper: "Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys"
Section IV-G: "Computational Considerations for Tree-Based Models"

Evaluates Random Forest interaction detection under residual-resampling permutation test
on the representative benchmark scenario:
- n = 150
- psi = 0.08 (Bilinear interaction)
- R = 100 replications
- B = 50 null refits
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

# Ensure repo root on path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import src.dgp as dgp
from src.methods.m1_hierarchical import prepare_features
from src.methods.m4_random_forest import M4RandomForest


def run_rf_benchmark(n_replications: int = 100, b_refits: int = 50, seed: int = 20261013) -> None:
    print("=" * 80)
    print("RANDOM FOREST BENCHMARK (Paper Section IV-G)")
    print(f"Scenario: base_n150_inter_med (n = 150, psi = 0.08, R = {n_replications}, B = {b_refits})")
    print("=" * 80)

    sc = dgp.build_scenario({"name": "base_n150_inter_med", "n": 150, "non_linear_form": "interaction", "psi": 0.08})
    seq = np.random.SeedSequence(seed)
    child_seeds = seq.spawn(n_replications)

    hits = []
    times = []

    t_start = time.time()
    for r in range(n_replications):
        t0 = time.perf_counter()
        df = dgp.generate(sc, seed=child_seeds[r])
        _, X_block2 = prepare_features(df)
        y = df["score_C"].to_numpy(dtype=np.float64)

        rf = M4RandomForest(random_state=int(child_seeds[r].generate_state(1)[0]))
        rf.fit(X_block2, y, tune_oob=True)
        rf.run_interaction_test(X_block2, y, b_null_refits=b_refits)

        elapsed = time.perf_counter() - t0
        hits.append(rf.detected_)
        times.append(elapsed)

        if (r + 1) % 10 == 0 or (r + 1) == n_replications:
            cur_p = np.mean(hits)
            cur_se = np.sqrt(cur_p * (1.0 - cur_p) / len(hits))
            print(f"[{r+1:3d}/{n_replications}] Detected: {rf.detected_} | Running Rate: {cur_p:.3f} (±{cur_se:.3f}) | Time/rep: {elapsed:.2f}s")

    t_total = time.time() - t_start
    final_p = float(np.mean(hits))
    final_se = float(np.sqrt(final_p * (1.0 - final_p) / n_replications))
    mean_time = float(np.mean(times))

    print("\n" + "=" * 80)
    print("RANDOM FOREST BENCHMARK RESULTS (Section IV-G)")
    print(f"Total Compute Time:       {t_total:.1f}s ({t_total/60:.2f} minutes)")
    print(f"Average Time per Fit:     {mean_time:.2f}s")
    print(f"Empirical Detection Rate: {final_p:.3f} (±{final_se:.3f} MCSE)")
    print("Comparison: Paper Section IV-G reports 0.48 (±0.05 MCSE) at 25.2 minutes.")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=100, help="Replications (default: 100)")
    parser.add_argument("--b-refits", type=int, default=50, help="Null refits (default: 50)")
    args = parser.parse_args()
    run_rf_benchmark(n_replications=args.reps, b_refits=args.b_refits)

