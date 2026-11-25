"""
Automated Data Quality & Risk Analytics Verification Tests.

Run with:
    python tests/test_pipeline.py
or:
    pytest tests/test_pipeline.py -v
"""

from pathlib import Path
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"
TABLE_DIR = BASE_DIR / "reports" / "tables"


def test_clean_portfolio_integrity():
    df = pd.read_csv(PROC_DIR / "portfolio_master.csv")
    assert len(df) > 24_000, "Expected 24K+ clean loans"
    assert df["loan_id"].duplicated().sum() == 0, "Duplicate loan_ids found"
    assert (df["annual_income"] > 0).all(), "Invalid non-positive income found"
    assert df["credit_score"].isna().sum() == 0, "Missing credit scores remain"
    assert df["employment_years"].isna().sum() == 0, "Missing employment years remain"


def test_sql_risk_tables_populated():
    for fname in [
        "sql_monthly_portfolio_trend.csv",
        "sql_credit_band_risk_matrix.csv",
        "sql_top_risk_purposes_by_city.csv",
        "sql_home_tenure_risk_breakdown.csv",
    ]:
        df = pd.read_csv(TABLE_DIR / fname)
        assert len(df) > 0, f"{fname} is empty"


def test_expected_loss_stress_monotonic():
    stress = pd.read_csv(PROC_DIR / "stress_test_summary.csv")
    vals = stress["total_expected_loss_cr"].tolist()
    assert vals[0] < vals[1] < vals[2], f"Stress EL must strictly increase: {vals}"


def test_ab_offer_primary_and_guardrail():
    ab = json.loads((PROC_DIR / "04_ab_offer_summary.json").read_text(encoding="utf-8"))
    assert ab["treatment_acceptance_pct"] > ab["control_acceptance_pct"]
    assert ab["p_value_primary"] < 0.05, "Expected significant primary lift"
    assert ab["guardrail_passed"] is True, "Default guardrail should pass"


def test_default_model_discrimination_and_lift():
    ms = json.loads((PROC_DIR / "05_default_model_summary.json").read_text(encoding="utf-8"))
    assert ms["roc_auc"] > 0.72, f"Expected ROC-AUC > 0.72, got {ms['roc_auc']}"
    assert ms["ks_statistic_pct"] > 35.0, f"Expected KS > 35%, got {ms['ks_statistic_pct']}%"
    scores = pd.read_csv(PROC_DIR / "loan_risk_scores.csv")
    assert (scores["predicted_pd"] >= 0).all() and (scores["predicted_pd"] <= 1).all()


def test_all_charts_and_report_generated():
    for fig in [
        "01_portfolio_eda.png",
        "03_vintage_heatmap.png",
        "04_expected_loss_stress.png",
        "05_ab_offer_test.png",
        "06_default_model.png",
    ]:
        p = FIG_DIR / fig
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/corrupt chart: {fig}"
    assert (BASE_DIR / "reports" / "EXECUTIVE_RISK_REPORT.md").exists()


if __name__ == "__main__":
    tests = [
        test_clean_portfolio_integrity,
        test_sql_risk_tables_populated,
        test_expected_loss_stress_monotonic,
        test_ab_offer_primary_and_guardrail,
        test_default_model_discrimination_and_lift,
        test_all_charts_and_report_generated,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} credit risk verification tests passed!")
