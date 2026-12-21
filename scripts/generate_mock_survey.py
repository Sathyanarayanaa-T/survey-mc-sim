#!/usr/bin/env python3
"""Generate synthetic mock survey dataset reproducing the empirical covariance structure.

Produces data/synthetic_mock_survey.csv (N = 183) with 36 five-point Likert items
(matching lavaan names Bi1..M4), reverse-keyed raw items as administered, plus
synthetic department, year, and affiliation categories matching cohort marginals.
Contains NO real student responses, names, or registration numbers.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.extensions import SURVEY_CORR_5

# Empirical 8-construct correlation matrix (N = 183) from Figure 4 / Table S7
# Order: A_tech, A_mkt, B_i, B_ii, B_iii, C, G, M
CORR_8 = np.array([
    [1.00, 0.34, 0.26, 0.17, 0.19, 0.25, 0.08, -0.06],
    [0.34, 1.00, 0.27, 0.33, 0.20, 0.35, 0.15, -0.03],
    [0.26, 0.27, 1.00, 0.29, 0.19, 0.33, 0.13,  0.04],
    [0.17, 0.33, 0.29, 1.00, 0.28, 0.51, 0.18,  0.05],
    [0.19, 0.20, 0.19, 0.28, 1.00, 0.27, 0.06,  0.00],
    [0.25, 0.35, 0.33, 0.51, 0.27, 1.00, 0.25, -0.02],
    [0.08, 0.15, 0.13, 0.18, 0.06, 0.25, 1.00,  0.11],
    [-0.06, -0.03, 0.04, 0.05, 0.00, -0.02, 0.11, 1.00],
], dtype=np.float64)
# Inject exact 5-predictor block from SURVEY_CORR_5
CORR_8[:5, :5] = SURVEY_CORR_5

# Construct definitions: (prefix, n_items, reverse_index_0based, loading_range)
CONSTRUCT_SPECS = [
    ("Atech", 5, 4, (0.58, 0.80)),
    ("Amkt", 4, 3, (0.62, 0.80)),
    ("Bi", 5, 4, (0.60, 0.82)),
    ("Bii", 4, 3, (0.62, 0.78)),
    ("Biii", 6, 5, (0.58, 0.78)),
    ("C", 4, 3, (0.60, 0.84)),
    ("G", 4, 3, (0.58, 0.82)),
    ("M", 4, 3, (0.58, 0.80)),
]


def generate_mock_survey(n: int = 183, seed: int = 20261124) -> pd.DataFrame:
    """Generate synthetic N=183 Likert survey data matching empirical covariance."""
    rng = np.random.default_rng(seed)

    # Ensure PSD covariance matrix
    eigvals, eigvecs = np.linalg.eigh(CORR_8)
    eigvals = np.maximum(eigvals, 1e-6)
    cov_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(cov_psd))
    corr_psd = cov_psd / np.outer(d, d)

    latents = rng.multivariate_normal(np.zeros(8), corr_psd, size=n)
    cut_points = np.array([-1.5, -0.5, 0.5, 1.5])
    ceiling_shift = 0.50  # reproduces empirical upper-category clustering

    cols: dict[str, np.ndarray] = {}
    for c_idx, (prefix, n_items, rev_idx, (l_min, l_max)) in enumerate(CONSTRUCT_SPECS):
        theta = latents[:, c_idx]
        loadings = np.linspace(l_min, l_max, n_items)
        for j in range(n_items):
            lam = loadings[j]
            is_rev = j == rev_idx
            eff_lam = -lam if is_rev else lam
            e_j = rng.normal(0.0, np.sqrt(max(0.0, 1.0 - lam**2)), size=n)
            x_star = eff_lam * theta + e_j
            x_std = (x_star - np.mean(x_star)) / (np.std(x_star) + 1e-12)
            shift = -ceiling_shift if is_rev else ceiling_shift
            likert = np.digitize(x_std + shift, cut_points) + 1
            cols[f"{prefix}{j + 1}"] = likert

    df = pd.DataFrame(cols)
    df["respondent_id"] = [f"MOCK_{i + 1:03d}" for i in range(n)]
    df["department"] = rng.choice(
        ["CSE", "AI_DS", "ECE", "MECH"],
        size=n,
        p=[0.503, 0.208, 0.180, 0.109],
    )
    df["year"] = rng.choice(["Final", "Third"], size=n, p=[0.770, 0.230])
    df["affiliation"] = rng.choice(
        ["Capstone", "Incubation", "Hackathon", "ResearchLab"],
        size=n,
        p=[0.443, 0.224, 0.191, 0.142],
    )
    return df


def main() -> None:
    out_dir = repo_root / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "synthetic_mock_survey.csv"
    df = generate_mock_survey(n=183, seed=20261124)
    df.to_csv(out_path, index=False)
    print(f"[+] Saved synthetic mock survey ({len(df)} rows, {df.shape[1]} cols) to {out_path}")


if __name__ == "__main__":
    main()
