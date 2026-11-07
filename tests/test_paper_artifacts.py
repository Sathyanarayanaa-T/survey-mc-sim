"""Test suite for paper figures and tables generation.

Paper: "Evaluating Econometric Regression, Regularized Selection, and Validity Screens in Small-Sample Likert Surveys"
Authors: Sathyanarayanaa T, Siddharth B, Sanjay S, Ashok M, Kumar Ramasamy
"""

from pathlib import Path
import pytest
import pandas as pd


def test_paper_figures_exist():
    """Verify that Figures 1 through 5 exist and have non-zero size."""
    fig_dir = Path("report/figures")
    expected_figures = [
        "figure1_dgp_diagnostics.png",
        "figure2_power_curves.png",
        "figure3_interaction_detection.png",
        "figure4_data_leakage.png",
        "figure5_sensitivity_heatmap.png",
    ]
    for fig_name in expected_figures:
        p = fig_dir / fig_name
        assert p.exists(), f"Missing figure: {fig_name}"
        assert p.stat().st_size > 10_000, f"Figure too small: {fig_name}"


def test_paper_tables_exist():
    """Verify that Tables I through V exist in both LaTeX and CSV format."""
    tab_dir = Path("report/tables")
    expected_tables = [
        "table1_data_generating_parameters",
        "table2_verification_diagnostics",
        "table3_inferential_power",
        "table4_psychometric_screens",
        "table5_data_leakage",
    ]
    for tab_name in expected_tables:
        csv_p = tab_dir / f"{tab_name}.csv"
        tex_p = tab_dir / f"{tab_name}.tex"
        assert csv_p.exists(), f"Missing CSV table: {csv_p}"
        assert tex_p.exists(), f"Missing LaTeX table: {tex_p}"
        assert csv_p.stat().st_size > 0
        assert tex_p.stat().st_size > 0

        # Verify CSV is parseable
        df = pd.read_csv(csv_p)
        assert len(df) > 0, f"Empty CSV table: {csv_p}"

