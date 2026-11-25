"""
Phase 1: Data Cleaning, Financial Ratio Engineering, Anomaly Flagging & Portfolio EDA.

Demonstrates:
  - Deduplication, domain-rule filtering (invalid negative income), median imputation
  - Financial feature engineering: Loan-to-Income (LTI), Credit Score Band, EMI estimate
  - Rule-based Anomaly / Fraud Risk flagging (extreme LTI + DTI combinations)
  - Loading clean Star Schema into SQLite (data/credit_risk.db) + Tableau-ready CSV exports
"""

from pathlib import Path
import json
import sqlite3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"
DB_PATH = BASE_DIR / "data" / "credit_risk.db"


def assign_credit_band(score: float) -> str:
    if score < 600:
        return "Poor (<600)"
    if score < 670:
        return "Fair (600-669)"
    if score < 740:
        return "Good (670-739)"
    if score < 800:
        return "Very Good (740-799)"
    return "Excellent (800+)"


def run_cleaning_and_eda() -> dict:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    b_raw = pd.read_csv(RAW_DIR / "borrowers.csv")
    l_raw = pd.read_csv(RAW_DIR / "loans.csv")
    v_raw = pd.read_csv(RAW_DIR / "vintage_repayments.csv")
    ab_raw = pd.read_csv(RAW_DIR / "ab_offer_test.csv")

    audit = {
        "raw_borrowers": int(len(b_raw)),
        "raw_loans": int(len(l_raw)),
        "duplicate_loans_removed": int(l_raw.duplicated(subset=["loan_id"]).sum()),
        "negative_income_removed": int((b_raw["annual_income"] <= 0).sum()),
        "missing_emp_years_imputed": int(b_raw["employment_years"].isna().sum()),
        "missing_credit_score_imputed": int(b_raw["credit_score"].isna().sum()),
    }

    # --- Clean Borrowers ---
    borrowers = b_raw.drop_duplicates(subset=["borrower_id"]).copy()
    borrowers = borrowers[borrowers["annual_income"] > 0].copy()
    borrowers["employment_years"] = borrowers["employment_years"].fillna(borrowers["employment_years"].median()).round(1)
    borrowers["credit_score"] = borrowers["credit_score"].fillna(borrowers["credit_score"].median()).round().astype(int)
    borrowers["credit_band"] = borrowers["credit_score"].apply(assign_credit_band)

    # --- Clean Loans ---
    loans = l_raw.drop_duplicates(subset=["loan_id"]).copy()
    loans["origination_date"] = pd.to_datetime(loans["origination_date"], errors="coerce")
    loans = loans.dropna(subset=["loan_id", "borrower_id", "origination_date", "loan_amount"])
    loans = loans[loans["borrower_id"].isin(borrowers["borrower_id"])].copy()

    # Feature engineering
    loans["origination_month"] = loans["origination_date"].dt.strftime("%Y-%m")
    loans["origination_quarter"] = loans["origination_date"].dt.to_period("Q").astype(str)

    # Monthly EMI formula: P * r * (1+r)^n / ((1+r)^n - 1)
    monthly_r = loans["interest_rate"] / 100.0 / 12.0
    n_m = loans["tenure_months"]
    loans["monthly_emi"] = np.round(
        loans["loan_amount"] * monthly_r * (1 + monthly_r) ** n_m / ((1 + monthly_r) ** n_m - 1), 2
    )

    merged = loans.merge(borrowers, on="borrower_id", how="inner")
    merged["loan_to_income_ratio"] = np.round(merged["loan_amount"] / merged["annual_income"], 3)
    merged["emi_to_monthly_income_pct"] = np.round(
        merged["monthly_emi"] / (merged["annual_income"] / 12.0) * 100.0, 2
    )

    # Anomaly / High-Risk Underwriting Flag (e.g., high LTI > 0.55 AND DTI > 45% AND score < 630)
    merged["underwriting_anomaly_flag"] = (
        (merged["loan_to_income_ratio"] > 0.55)
        & (merged["dti_pct"] > 45.0)
        & (merged["credit_score"] < 630)
    ).astype(int)

    # Save clean CSVs (ready for Tableau & Power BI)
    loans_export = loans.copy()
    loans_export["origination_date"] = loans_export["origination_date"].dt.strftime("%Y-%m-%d")
    merged_export = merged.copy()
    merged_export["origination_date"] = merged_export["origination_date"].dt.strftime("%Y-%m-%d")

    borrowers.to_csv(PROC_DIR / "borrowers_clean.csv", index=False)
    loans_export.to_csv(PROC_DIR / "loans_clean.csv", index=False)
    merged_export.to_csv(PROC_DIR / "portfolio_master.csv", index=False)

    # Load Star Schema into SQLite Analytical Warehouse
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    borrowers.to_sql("dim_borrowers", conn, if_exists="replace", index=False)
    loans_export.to_sql("fact_loans", conn, if_exists="replace", index=False)
    v_raw.to_sql("fact_vintage", conn, if_exists="replace", index=False)
    ab_raw.to_sql("fact_ab_offer", conn, if_exists="replace", index=False)
    conn.close()

    audit["clean_loans"] = int(len(merged))
    audit["total_disbursed_cr"] = round(float(merged["loan_amount"].sum() / 1e7), 2)
    audit["overall_default_rate_pct"] = round(float(merged["defaulted"].mean() * 100), 2)
    audit["total_realized_loss_cr"] = round(float(merged["realized_loss"].sum() / 1e7), 2)
    audit["avg_interest_rate_pct"] = round(float(merged["interest_rate"].mean()), 2)
    audit["anomalies_flagged"] = int(merged["underwriting_anomaly_flag"].sum())

    # --- 4-Panel Portfolio EDA Chart ---
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Credit Risk Portfolio — Exploratory Data Analysis", fontsize=16, fontweight="bold")

    band_order = ["Poor (<600)", "Fair (600-669)", "Good (670-739)", "Very Good (740-799)", "Excellent (800+)"]
    band_def = merged.groupby("credit_band")["defaulted"].mean().reindex(band_order) * 100
    b_colors = ["#dc2626", "#ea580c", "#eab308", "#22c55e", "#15803d"]
    bars = axes[0, 0].bar(band_def.index, band_def.values, color=b_colors)
    axes[0, 0].set_title("Default Rate (%) by Credit Score Band", fontweight="bold")
    axes[0, 0].set_ylabel("Default Rate (%)")
    axes[0, 0].tick_params(axis="x", rotation=18)
    for bar, v in zip(bars, band_def.values):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold")

    purp_def = (merged.groupby("loan_purpose")["defaulted"].mean() * 100).sort_values(ascending=True)
    purp_def.plot(kind="barh", ax=axes[0, 1], color="#3b82f6")
    axes[0, 1].set_title("Default Rate (%) by Loan Purpose", fontweight="bold")
    axes[0, 1].set_xlabel("Default Rate (%)")

    # DTI distribution: Defaulted vs Non-Defaulted
    sns.kdeplot(data=merged, x="dti_pct", hue="defaulted", fill=True, ax=axes[1, 0], palette={0: "#10b981", 1: "#ef4444"})
    axes[1, 0].set_title("Debt-to-Income (DTI %) Distribution: Paid vs Defaulted", fontweight="bold")
    axes[1, 0].set_xlabel("DTI (%)")
    axes[1, 0].legend(title="Defaulted", labels=["Defaulted (1)", "Performing (0)"])

    # Monthly Disbursement Volume (INR Crores)
    m_vol = merged.groupby("origination_month")["loan_amount"].sum() / 1e7
    axes[1, 1].plot(m_vol.index, m_vol.values, marker="o", linewidth=2, color="#6366f1")
    axes[1, 1].set_title("Monthly Loan Disbursement Volume (₹ Crores)", fontweight="bold")
    axes[1, 1].set_ylabel("Disbursed (₹ Cr)")
    axes[1, 1].set_xticks(range(0, len(m_vol), 3))
    axes[1, 1].set_xticklabels(m_vol.index[::3], rotation=40, ha="right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIG_DIR / "01_portfolio_eda.png", dpi=150)
    plt.close()

    with open(PROC_DIR / "01_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(
        f"[Phase 1 - EDA] Clean Loans: {audit['clean_loans']:,} | Disbursed: INR {audit['total_disbursed_cr']} Cr | "
        f"Default Rate: {audit['overall_default_rate_pct']}% | Realized Loss: INR {audit['total_realized_loss_cr']} Cr"
    )
    return audit


if __name__ == "__main__":
    run_cleaning_and_eda()
