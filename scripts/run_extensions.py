#!/usr/bin/env python3
"""Master Extension Runner for Calibrated Inference & Interaction Screening Nulls.

SPEC / Extension Plan:
- A1: Calibrated p-values for H1 and H2 (n=183, R=5,000, Base & Survey-calibrated DGPs)
- A2: Extra null scenarios N0-N5 for M2b, M2c, and M3 (n in {150, 183}, R=1,000, psi=0)
- A3: Stability selection theoretical bound checks
- A4: Clustered null (ICC 0.05, 0.10) and complementary-pairs stability selection
- A5: Seed reproducibility, Parquet shards, and CSV summary tables
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.extensions import (
    evaluate_h1_h2,
    evaluate_interaction_screening,
    generate_extended_dataset,
    get_rng,
)

RESULTS_DIR = repo_root / "results"
TABLES_DIR = repo_root / "report" / "tables"
FIGURES_DIR = repo_root / "report" / "figures"


# -----------------------------------------------------------------------------
# Part A1: Calibrated p-values for H1 & H2 (R = 5,000)
# -----------------------------------------------------------------------------
def run_single_h1_rep(scn_type: str, n: int, scn_id: int, rep: int) -> dict[str, Any]:
    rng = get_rng(scn_id, rep)
    df = generate_extended_dataset(scn_type, n=n, rng=rng)
    res = evaluate_h1_h2(df)
    res["rep"] = rep
    res["scenario"] = scn_type
    res["n"] = n
    return res


def run_a1_calibrated_inference(n_jobs: int = 6, R: int = 5000) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print(f"PART A1: CALIBRATED P-VALUES FOR H1 & H2 (n = 183, R = {R:,})")
    print("=" * 80)

    scenarios = [
        ("h1_null_base", 101),
        ("h1_null_survey", 102),
        ("h2_null_base", 103),
        ("h2_null_survey", 104),
    ]

    all_summaries = []

    for scn_type, scn_id in scenarios:
        shard_path = RESULTS_DIR / f"ext_a1_{scn_type}_n183.parquet"
        if shard_path.exists():
            print(f"--> [Resume] Loading existing {shard_path.name}...")
            df_shard = pd.read_parquet(shard_path)
        else:
            print(f"--> Running {scn_type} (R = {R:,}) on {n_jobs} cores...")
            t0 = time.perf_counter()
            rows = Parallel(n_jobs=n_jobs)(
                delayed(run_single_h1_rep)(scn_type, 183, scn_id, rep) for rep in range(R)
            )
            df_shard = pd.DataFrame(rows)
            df_shard.to_parquet(shard_path, index=False)
            dur = time.perf_counter() - t0
            print(f"    Saved {shard_path.name} ({dur:.1f}s)")

        # Summary stats
        rej_rate_05 = float(df_shard["h1_rejected"].mean())
        share_le_018 = float(df_shard["h1_p_le_018"].mean())
        mcse_05 = np.sqrt(rej_rate_05 * (1.0 - rej_rate_05) / R)
        mcse_018 = np.sqrt(share_le_018 * (1.0 - share_le_018) / R)

        h2_rej = float(df_shard["h2_rejected"].mean())
        h2_ge_survey = float(df_shard["h2_contrast_ge_survey"].mean())
        h2_mcse_05 = np.sqrt(h2_rej * (1.0 - h2_rej) / R)
        h2_mcse_survey = np.sqrt(h2_ge_survey * (1.0 - h2_ge_survey) / R)

        all_summaries.append({
            "Scenario": scn_type,
            "Sample Size n": 183,
            "Replications R": R,
            "H1 Rejection Rate (alpha=0.05)": f"{rej_rate_05:.4f} (±{mcse_05:.4f})",
            "H1 Calibrated p-val (share <= 0.0181)": f"{share_le_018:.4f} (±{mcse_018:.4f})",
            "H2 Rejection Rate (alpha=0.05)": f"{h2_rej:.4f} (±{h2_mcse_05:.4f})",
            "H2 Calibrated p-val (share |t| >= 2.339)": f"{h2_ge_survey:.4f} (±{h2_mcse_survey:.4f})",
        })

    df_summary = pd.DataFrame(all_summaries)
    csv_path = TABLES_DIR / "table_ext_a1_calibrated_pvalues.csv"
    df_summary.to_csv(csv_path, index=False)
    print(f"\n[+] Saved Table A1 to {csv_path}")
    print(df_summary.to_string(index=False))
    return df_summary


# -----------------------------------------------------------------------------
# Part A2: Extra Null Scenarios for Interaction Screening (R = 1,000)
# -----------------------------------------------------------------------------
def run_single_interaction_rep(
    scn_type: str,
    n: int,
    scn_id: int,
    rep: int,
    psi_q: float = 0.0,
    resample_method: str = "bootstrap",
) -> dict[str, Any]:
    rng = get_rng(scn_id, rep)
    df = generate_extended_dataset(scn_type, n=n, rng=rng, psi_q=psi_q)
    child_int_seed = int(rng.integers(1, 1_000_000_000))
    res = evaluate_interaction_screening(df, seed=child_int_seed, resample_method=resample_method)
    res["rep"] = rep
    res["scenario"] = scn_type
    res["n"] = n
    res["psi_q"] = psi_q
    return res


def run_a2_interaction_nulls(n_jobs: int = 6, R: int = 1000) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print(f"PART A2: EXTRA NULL SCENARIOS FOR INTERACTION SCREENING (R = {R:,})")
    print("=" * 80)

    # Benchmark single rep first (Run discipline A5)
    t0_b = time.perf_counter()
    _ = run_single_interaction_rep("N0_baseline", 183, 999, 0)
    dur_b = time.perf_counter() - t0_b
    print(f"[Run Discipline] Single M3 replication runtime: {dur_b:.3f}s. Estimated ~{dur_b * R / n_jobs:.1f}s per scenario.")

    scenarios = [
        ("N0_baseline", "Baseline Null", 0.0, 201),
        ("N1_high_corr", "Contextual Corr 0.50", 0.0, 202),
        ("N2_survey_corr", "Survey Correlation", 0.0, 203),
        ("N3_heteroscedastic", "Heteroscedastic Noise", 0.0, 204),
        ("N4_ceiling_shift", "Ceiling Shift +0.6", 0.0, 205),
        ("N5_curvature", "Curvature Null (psi_q=0.03)", 0.03, 206),
        ("N5_curvature", "Curvature Null (psi_q=0.08)", 0.08, 207),
    ]

    sample_sizes = [150, 183]
    all_rows = []

    for n in sample_sizes:
        for scn_type, label, psi_q, base_id in scenarios:
            scn_id = base_id + (100 if n == 183 else 0)
            psi_tag = f"_psi{int(psi_q * 100):02d}" if psi_q > 0.0 else ""
            shard_name = f"ext_a2_{scn_type}{psi_tag}_n{n}.parquet"
            shard_path = RESULTS_DIR / shard_name
            if shard_path.exists():
                print(f"--> [Resume] Loading existing {shard_name}...")
                df_shard = pd.read_parquet(shard_path)
            else:
                print(f"--> Running {label} at n={n} (R={R:,}) on {n_jobs} cores...")
                t0 = time.perf_counter()
                results = Parallel(n_jobs=n_jobs)(
                    delayed(run_single_interaction_rep)(
                        scn_type, n, scn_id, rep, psi_q=psi_q
                    )
                    for rep in range(R)
                )
                df_shard = pd.DataFrame(results)
                df_shard.to_parquet(shard_path, index=False)
                dur = time.perf_counter() - t0
                print(f"    Saved {shard_name} ({dur:.1f}s)")

            m2b_fwer = float(df_shard["m2b_detected"].mean())
            m2b_mcse = np.sqrt(m2b_fwer * (1.0 - m2b_fwer) / R)

            m2c_fdr_rate = float(df_shard["m2c_detected"].mean())
            m2c_mcse = np.sqrt(m2c_fdr_rate * (1.0 - m2c_fdr_rate) / R)

            m3_fwer = float(df_shard["m3_detected"].mean())
            m3_mcse = np.sqrt(m3_fwer * (1.0 - m3_fwer) / R)

            m3_avg_q = float(df_shard["m3_avg_q"].mean())
            m3_max_p_freq = float(df_shard["m3_max_product_freq"].mean())

            # Theoretical Meinshausen & Buhlmann Bound (A3)
            # E[V] <= q^2 / ((2*pi - 1) * p), with pi = 0.70, p = 10 penalized interaction terms
            pi_thr = 0.70
            p_cand = 10
            denom = (2.0 * pi_thr - 1.0) * p_cand  # 0.40 * 10 = 4.0
            mb_bound = (m3_avg_q ** 2) / denom

            all_rows.append({
                "Scenario ID": scn_type + psi_tag,
                "Description": label,
                "Sample Size n": n,
                "M2b Holm FWER": f"{m2b_fwer:.3f} (±{m2b_mcse:.3f})",
                "M2c Unadjusted FWER": f"{m2c_fdr_rate:.3f} (±{m2c_mcse:.3f})",
                "M3 Stability FWER": f"{m3_fwer:.3f} (±{m3_mcse:.3f})",
                "M3 Max Product Freq": f"{m3_max_p_freq:.3f}",
                "M3 Mean Terms q": f"{m3_avg_q:.2f}",
                "M&B Bound E[V]": f"{mb_bound:.2f}",
            })

    df_a2 = pd.DataFrame(all_rows)
    csv_path = TABLES_DIR / "table_ext_a2_interaction_nulls.csv"
    df_a2.to_csv(csv_path, index=False)
    print(f"\n[+] Saved Table A2 to {csv_path}")
    print(df_a2.to_string(index=False))
    return df_a2


# -----------------------------------------------------------------------------
# Part A4: Optional Extensions (Clustered Null & Complementary Pairs)
# -----------------------------------------------------------------------------
def run_a4_optional_extensions(n_jobs: int = 6, R: int = 2000) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print(f"PART A4: OPTIONAL EXTENSIONS (CLUSTERED NULL & COMPLEMENTARY PAIRS)")
    print("=" * 80)

    # 1. Clustered Null
    def run_cluster_rep(icc: float, scn_id: int, rep: int) -> dict[str, float]:
        rng = get_rng(scn_id, rep)
        df = generate_extended_dataset("clustered_null", n=184, rng=rng, icc=icc, cluster_size=4)
        # Evaluate standard HC3
        res_hc3 = evaluate_h1_h2(df, cluster_col=None)
        # Evaluate cluster-robust
        res_cl = evaluate_h1_h2(df, cluster_col="team_id")
        return {
            "h1_rej_hc3": res_hc3["h1_rejected"],
            "h1_rej_cl": res_cl["h1_rejected"],
            "h2_rej_hc3": res_hc3["h2_rejected"],
            "h2_rej_cl": res_cl["h2_rejected"],
        }

    cluster_summaries = []
    for icc, scn_id in [(0.05, 301), (0.10, 302)]:
        print(f"--> Running Clustered Null (ICC = {icc}, n = 184, R = {R:,})...")
        t0 = time.perf_counter()
        rows = Parallel(n_jobs=n_jobs)(
            delayed(run_cluster_rep)(icc, scn_id, rep) for rep in range(R)
        )
        df_cl = pd.DataFrame(rows)
        dur = time.perf_counter() - t0
        print(f"    Completed in {dur:.1f}s")

        cluster_summaries.append({
            "Experiment": f"Clustered Null (ICC={icc})",
            "H1 Type I (HC3)": f"{df_cl['h1_rej_hc3'].mean():.4f}",
            "H1 Type I (Cluster-Robust)": f"{df_cl['h1_rej_cl'].mean():.4f}",
            "H2 Type I (HC3)": f"{df_cl['h2_rej_hc3'].mean():.4f}",
            "H2 Type I (Cluster-Robust)": f"{df_cl['h2_rej_cl'].mean():.4f}",
        })

    # 2. Complementary Pairs M3 Stability Selection
    print("--> Running Complementary Pairs M3 Stability Selection on N0 (n=183, R=1,000)...")
    rows_cp = Parallel(n_jobs=n_jobs)(
        delayed(run_single_interaction_rep)(
            "N0_baseline", 183, 401, rep, psi_q=0.0, resample_method="complementary_pairs"
        )
        for rep in range(1000)
    )
    df_cp = pd.DataFrame(rows_cp)
    fwer_cp = df_cp["m3_detected"].mean()
    q_cp = df_cp["m3_avg_q"].mean()

    cluster_summaries.append({
        "Experiment": "M3 Complementary Pairs (Half-Sample)",
        "H1 Type I (HC3)": "-",
        "H1 Type I (Cluster-Robust)": "-",
        "H2 Type I (HC3)": f"M3 FWER = {fwer_cp:.3f} (Mean q = {q_cp:.2f})",
        "H2 Type I (Cluster-Robust)": "-",
    })

    df_a4 = pd.DataFrame(cluster_summaries)
    csv_path = TABLES_DIR / "table_ext_a4_clustered_and_cp.csv"
    df_a4.to_csv(csv_path, index=False)
    print(f"\n[+] Saved Table A4 to {csv_path}")
    print(df_a4.to_string(index=False))
    return df_a4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Master Extension Runner")
    parser.add_argument("--n-jobs", type=int, default=6, help="Parallel worker threads")
    parser.add_argument("--skip-a4", action="store_true", help="Skip optional A4 extensions")
    args = parser.parse_args()

    t_start = time.perf_counter()

    # Part A1
    df_a1 = run_a1_calibrated_inference(n_jobs=args.n_jobs, R=5000)

    # Part A2 & A3
    df_a2 = run_a2_interaction_nulls(n_jobs=args.n_jobs, R=1000)

    # Part A4
    if not args.skip_a4:
        df_a4 = run_a4_optional_extensions(n_jobs=args.n_jobs, R=2000)

    total_dur = time.perf_counter() - t_start
    print("\n" + "=" * 80)
    print(f"ALL EXTENSION EXPERIMENTS COMPLETED IN {total_dur:.1f}s ({total_dur / 60:.1f} min)")
    print("=" * 80)
