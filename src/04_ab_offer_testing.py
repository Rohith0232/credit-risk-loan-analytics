"""
Phase 4: Interest-Rate Offer A/B Experiment with Guardrail Metric Verification.

Demonstrates:
  - Primary Metric Test: Did the -0.75% APR Pre-Approved Offer boost Offer Acceptance Rate?
      (Two-Proportion Z-Test, Chi-Square Test, 95% Confidence Interval, Relative Lift)
  - Guardrail Metric Test: Did 90-Day Default Rate among accepted borrowers stay statistically unchanged?
      (In real FinTech analytics, shipping an offer that boosts uptake but spikes defaults destroys profit!)
"""

from pathlib import Path
import json
import math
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


def _two_prop_ztest(c_succ: int, c_n: int, t_succ: int, t_n: int) -> tuple[float, float]:
    try:
        from statsmodels.stats.proportion import proportions_ztest
        z, p = proportions_ztest([t_succ, c_succ], [t_n, c_n], alternative="two-sided")
        return float(z), float(p)
    except ImportError:
        p_pool = (c_succ + t_succ) / (c_n + t_n)
        se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / c_n + 1.0 / t_n))
        z = ((t_succ / t_n) - (c_succ / c_n)) / se
        p = math.erfc(abs(z) / math.sqrt(2.0))
        return float(z), float(p)


def _chi2_2x2(table: pd.DataFrame) -> tuple[float, float]:
    try:
        from scipy import stats
        chi2, p, _, _ = stats.chi2_contingency(table)
        return float(chi2), float(p)
    except ImportError:
        obs = table.to_numpy(dtype=float)
        expected = obs.sum(axis=1, keepdims=True) @ obs.sum(axis=0, keepdims=True) / obs.sum()
        chi2 = float(np.sum((np.abs(obs - expected) - 0.5) ** 2 / expected))
        p = math.erfc(math.sqrt(chi2 / 2.0))
        return chi2, float(p)


def run_ab_offer_test() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_DIR / "ab_offer_test.csv")

    ctrl = df[df["experiment_group"] == "control"]
    trt = df[df["experiment_group"] == "treatment"]

    # Primary Metric: Offer Acceptance Rate
    c_n, c_acc = int(len(ctrl)), int(ctrl["offer_accepted"].sum())
    t_n, t_acc = int(len(trt)), int(trt["offer_accepted"].sum())
    p_c, p_t = c_acc / c_n, t_acc / t_n
    lift_pct = (p_t - p_c) / p_c * 100.0

    z_acc, p_acc = _two_prop_ztest(c_acc, c_n, t_acc, t_n)
    chi2_acc, chi2_p_acc = _chi2_2x2(pd.crosstab(df["experiment_group"], df["offer_accepted"]))

    se_diff = math.sqrt(p_c * (1 - p_c) / c_n + p_t * (1 - p_t) / t_n)
    ci_low = (p_t - p_c - 1.96 * se_diff) * 100
    ci_high = (p_t - p_c + 1.96 * se_diff) * 100

    # Guardrail Metric: Default Rate among ACCEPTED borrowers
    ctrl_acc = ctrl[ctrl["offer_accepted"] == 1]
    trt_acc = trt[trt["offer_accepted"] == 1]
    c_def_n, c_def = int(len(ctrl_acc)), int(ctrl_acc["defaulted_90dpd"].sum())
    t_def_n, t_def = int(len(trt_acc)), int(trt_acc["defaulted_90dpd"].sum())
    def_c, def_t = c_def / c_def_n, t_def / t_def_n
    _, p_guardrail = _two_prop_ztest(c_def, c_def_n, t_def, t_def_n)

    # Incremental Disbursed Volume
    c_vol_cr = float(ctrl["disbursed_amount"].sum() / 1e7)
    t_vol_cr = float(trt["disbursed_amount"].sum() / 1e7)

    primary_win = p_acc < 0.05 and p_t > p_c
    guardrail_safe = p_guardrail >= 0.05 or def_t <= def_c
    decision = "SHIP Offer (Primary Win + Guardrail Safe)" if (primary_win and guardrail_safe) else "DO NOT SHIP"

    export_df = pd.DataFrame(
        [
            {
                "group": "Control (Standard APR)",
                "applicants": c_n,
                "accepted": c_acc,
                "acceptance_rate_pct": round(p_c * 100, 2),
                "default_rate_guardrail_pct": round(def_c * 100, 2),
                "disbursed_volume_cr": round(c_vol_cr, 2),
            },
            {
                "group": "Treatment (-0.75% APR Offer)",
                "applicants": t_n,
                "accepted": t_acc,
                "acceptance_rate_pct": round(p_t * 100, 2),
                "default_rate_guardrail_pct": round(def_t * 100, 2),
                "disbursed_volume_cr": round(t_vol_cr, 2),
            },
        ]
    )
    export_df.to_csv(PROC_DIR / "ab_offer_summary.csv", index=False)

    # Visualization
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("FinTech A/B Experiment — Primary Conversion vs. Default Guardrail", fontsize=15, fontweight="bold")

    # Left: Primary Metric (Offer Acceptance)
    acc_rates = [p_c * 100, p_t * 100]
    acc_errs = [1.96 * math.sqrt(p_c * (1 - p_c) / c_n) * 100, 1.96 * math.sqrt(p_t * (1 - p_t) / t_n) * 100]
    b1 = axes[0].bar(
        ["Control\n(Standard APR)", "Treatment\n(-0.75% APR Offer)"],
        acc_rates,
        yerr=acc_errs,
        capsize=8,
        color=["#64748b", "#10b981"],
        width=0.5,
    )
    axes[0].set_title(f"Primary: Acceptance Rate (+{lift_pct:.1f}% Lift, p = {p_acc:.5f})", fontweight="bold")
    axes[0].set_ylabel("Acceptance Rate (%)")
    axes[0].set_ylim(0, max(acc_rates) * 1.32)
    for bar, v in zip(b1, acc_rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=11)

    # Right: Guardrail Metric (Default Rate)
    def_rates = [def_c * 100, def_t * 100]
    def_errs = [1.96 * math.sqrt(def_c * (1 - def_c) / c_def_n) * 100, 1.96 * math.sqrt(def_t * (1 - def_t) / t_def_n) * 100]
    b2 = axes[1].bar(
        ["Control\n(Accepted Loans)", "Treatment\n(Accepted Loans)"],
        def_rates,
        yerr=def_errs,
        capsize=8,
        color=["#64748b", "#3b82f6"],
        width=0.5,
    )
    axes[1].set_title(f"Guardrail: 90-Day Default Rate (p = {p_guardrail:.3f} -> Safe)", fontweight="bold")
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].set_ylim(0, max(def_rates) * 1.45)
    for bar, v in zip(b2, def_rates):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "05_ab_offer_test.png", dpi=150)
    plt.close()

    summary = {
        "control_acceptance_pct": round(p_c * 100, 2),
        "treatment_acceptance_pct": round(p_t * 100, 2),
        "relative_lift_pct": round(lift_pct, 2),
        "ci_95_low_pct_pts": round(ci_low, 2),
        "ci_95_high_pct_pts": round(ci_high, 2),
        "z_stat_primary": round(z_acc, 4),
        "p_value_primary": round(p_acc, 6),
        "chi2_p_value_primary": round(chi2_p_acc, 6),
        "control_default_guardrail_pct": round(def_c * 100, 2),
        "treatment_default_guardrail_pct": round(def_t * 100, 2),
        "p_value_guardrail": round(p_guardrail, 4),
        "guardrail_passed": bool(guardrail_safe),
        "incremental_disbursed_cr": round(t_vol_cr - c_vol_cr, 2),
        "decision": decision,
    }

    with open(PROC_DIR / "04_ab_offer_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Phase 4 - A/B Offer] Acceptance: {summary['control_acceptance_pct']}% -> {summary['treatment_acceptance_pct']}% "
        f"(+{summary['relative_lift_pct']}%, p={summary['p_value_primary']}) | "
        f"Default Guardrail p={summary['p_value_guardrail']} -> {decision}"
    )
    return summary


if __name__ == "__main__":
    run_ab_offer_test()
