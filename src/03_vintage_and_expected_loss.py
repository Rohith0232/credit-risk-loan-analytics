"""
Phase 3: Quarterly Vintage Analysis & Expected Credit Loss (EL = PD x LGD x EAD) + Stress Testing.

Demonstrates:
  - Vintage Delinquency Curves (banking's cohort analysis by origination quarter x Months on Book)
  - Basel-style Expected Loss modeling: EL = PD * LGD * EAD across Credit Score Bands
  - Macro Economic Stress Testing (Baseline vs Moderate Recession +2% PD vs Severe Shock +5% PD)
"""

from pathlib import Path
import json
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

BAND_ORDER = ["Poor (<600)", "Fair (600-669)", "Good (670-739)", "Very Good (740-799)", "Excellent (800+)"]


def run_vintage_and_expected_loss() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    vintage = pd.read_csv(RAW_DIR / "vintage_repayments.csv")
    portfolio = pd.read_csv(PROC_DIR / "portfolio_master.csv")

    # =========================================================================
    # PART A: Vintage Delinquency Heatmap (Origination Quarter x Months on Book)
    # =========================================================================
    v_pivot = vintage.pivot(index="vintage_quarter", columns="months_on_book", values="cumulative_default_rate_pct")
    v_pivot.to_csv(PROC_DIR / "vintage_matrix.csv")
    vintage.to_csv(PROC_DIR / "vintage_long.csv", index=False)

    plt.figure(figsize=(13, 6.5))
    sns.heatmap(
        v_pivot,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "Cumulative 90+ DPD Default Rate (%)"},
    )
    plt.title("Quarterly Vintage Analysis — Cumulative 90+ DPD Default Curve (%)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Months on Book (MOB)")
    plt.ylabel("Loan Origination Quarter (Vintage)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_vintage_heatmap.png", dpi=150)
    plt.close()

    # =========================================================================
    # PART B: Expected Credit Loss (EL = PD * LGD * EAD) & Macro Stress Test
    # =========================================================================
    el_rows = []
    for band in BAND_ORDER:
        grp = portfolio[portfolio["credit_band"] == band]
        if grp.empty:
            continue
        pd_rate = float(grp["defaulted"].mean())
        lgd_rate = float(grp["lgd_rate"].mean())
        ead_cr = float(grp["loan_amount"].sum() / 1e7)  # Portfolio Exposure in INR Crores
        avg_apr = float(grp["interest_rate"].mean())

        # Expected Loss = PD * LGD * EAD (using 70% average remaining principal factor for active book)
        active_ead_cr = ead_cr * 0.70
        el_base_cr = active_ead_cr * pd_rate * lgd_rate
        el_mod_cr = active_ead_cr * min(1.0, pd_rate + 0.02) * lgd_rate
        el_sev_cr = active_ead_cr * min(1.0, pd_rate + 0.05) * lgd_rate

        el_rows.append(
            {
                "credit_band": band,
                "loans": int(len(grp)),
                "total_exposure_cr": round(ead_cr, 2),
                "empirical_pd_pct": round(pd_rate * 100, 2),
                "avg_lgd_pct": round(lgd_rate * 100, 2),
                "avg_apr_pct": round(avg_apr, 2),
                "expected_loss_base_cr": round(el_base_cr, 2),
                "stress_moderate_el_cr": round(el_mod_cr, 2),
                "stress_severe_el_cr": round(el_sev_cr, 2),
            }
        )

    el_df = pd.DataFrame(el_rows)
    el_df["el_share_pct"] = (el_df["expected_loss_base_cr"] / el_df["expected_loss_base_cr"].sum() * 100).round(2)
    el_df.to_csv(PROC_DIR / "expected_loss_by_band.csv", index=False)

    # Stress Test Summary Table
    stress_df = pd.DataFrame(
        [
            {"scenario": "Baseline (Current PD)", "total_expected_loss_cr": round(el_df["expected_loss_base_cr"].sum(), 2)},
            {"scenario": "Moderate Stress (+2% PD)", "total_expected_loss_cr": round(el_df["stress_moderate_el_cr"].sum(), 2)},
            {"scenario": "Severe Recession (+5% PD)", "total_expected_loss_cr": round(el_df["stress_severe_el_cr"].sum(), 2)},
        ]
    )
    stress_df.to_csv(PROC_DIR / "stress_test_summary.csv", index=False)

    # Visualization
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.suptitle("Expected Credit Loss (PD × LGD × EAD) & Macro Stress Testing", fontsize=15, fontweight="bold")

    x = np.arange(len(el_df))
    w = 0.28
    axes[0].bar(x - w, el_df["expected_loss_base_cr"], width=w, label="Baseline", color="#3b82f6")
    axes[0].bar(x, el_df["stress_moderate_el_cr"], width=w, label="Moderate (+2% PD)", color="#f59e0b")
    axes[0].bar(x + w, el_df["stress_severe_el_cr"], width=w, label="Severe (+5% PD)", color="#dc2626")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(el_df["credit_band"], rotation=18, ha="right")
    axes[0].set_ylabel("Expected Loss (₹ Crores)")
    axes[0].set_title("Expected Loss by Credit Score Band", fontweight="bold")
    axes[0].legend()

    s_bars = axes[1].bar(
        stress_df["scenario"], stress_df["total_expected_loss_cr"], color=["#3b82f6", "#f59e0b", "#dc2626"], width=0.52
    )
    axes[1].set_title("Total Portfolio Expected Loss Under Stress Scenarios", fontweight="bold")
    axes[1].set_ylabel("Total Expected Loss (₹ Crores)")
    axes[1].tick_params(axis="x", rotation=12)
    for bar, val in zip(s_bars, stress_df["total_expected_loss_cr"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"₹{val:.1f} Cr", ha="center", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "04_expected_loss_stress.png", dpi=150)
    plt.close()

    poor_fair = el_df[el_df["credit_band"].isin(["Poor (<600)", "Fair (600-669)"])]
    mob12_avg = round(float(v_pivot[12].dropna().mean()), 2) if 12 in v_pivot.columns else None

    summary = {
        "avg_mob12_default_rate_pct": mob12_avg,
        "baseline_expected_loss_cr": float(stress_df.iloc[0]["total_expected_loss_cr"]),
        "moderate_stress_el_cr": float(stress_df.iloc[1]["total_expected_loss_cr"]),
        "severe_stress_el_cr": float(stress_df.iloc[2]["total_expected_loss_cr"]),
        "subprime_loan_share_pct": round(float(poor_fair["loans"].sum() / el_df["loans"].sum() * 100), 2),
        "subprime_el_share_pct": round(float(poor_fair["el_share_pct"].sum()), 2),
    }

    with open(PROC_DIR / "03_vintage_el_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Phase 3 - Vintage & EL] MOB-12 Avg Default: {summary['avg_mob12_default_rate_pct']}% | "
        f"Baseline EL: INR {summary['baseline_expected_loss_cr']} Cr | "
        f"Severe Stress EL: INR {summary['severe_stress_el_cr']} Cr"
    )
    return summary


if __name__ == "__main__":
    run_vintage_and_expected_loss()
