"""
Phase 5: Credit Default Risk Scoring Model (Probability of Default — PD).

Demonstrates:
  - Out-of-time temporal split (Train on 2024 loans, Test on 2025 loans — real banking validation!)
  - Standardized Logistic Regression (Scikit-learn when installed, exact L2 NumPy fallback)
  - Banking Risk Metrics: ROC-AUC, KS Statistic (Kolmogorov-Smirnov), Gini Coefficient, Risk Deciles
  - Exporting loan-level Risk Grades (A-E) & Predicted PD for Tableau & Underwriting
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
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"


def _roc_ks(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    order = np.argsort(-y_score)
    y_s = y_true[order]
    pos = max(int(np.sum(y_s == 1)), 1)
    neg = max(int(np.sum(y_s == 0)), 1)
    tpr = np.cumsum(y_s == 1) / pos
    fpr = np.cumsum(y_s == 0) / neg
    ks_stat = float(np.max(np.abs(tpr - fpr)))
    tpr_f = np.concatenate([[0.0], tpr, [1.0]])
    fpr_f = np.concatenate([[0.0], fpr, [1.0]])
    auc = float(np.trapezoid(tpr_f, fpr_f)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_f, fpr_f))
    return fpr_f, tpr_f, auc, ks_stat


def _fit_predict_logistic(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, X_all: np.ndarray):
    mean = X_tr.mean(axis=0)
    std = np.where(X_tr.std(axis=0) == 0, 1.0, X_tr.std(axis=0))
    Z_tr = (X_tr - mean) / std
    Z_te = (X_te - mean) / std
    Z_all = (X_all - mean) / std

    try:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(Z_tr, y_tr)
        return (
            clf.predict_proba(Z_te)[:, 1],
            clf.predict_proba(Z_all)[:, 1],
            clf.coef_[0],
        )
    except ImportError:
        n, m = Z_tr.shape
        w = np.zeros(m, dtype=float)
        b = 0.0
        for _ in range(1500):
            p = 1.0 / (1.0 + np.exp(-np.clip(Z_tr @ w + b, -30, 30)))
            err = p - y_tr
            w -= 0.15 * ((Z_tr.T @ err) / n + 0.005 * w)
            b -= 0.15 * float(np.mean(err))
        p_te = 1.0 / (1.0 + np.exp(-np.clip(Z_te @ w + b, -30, 30)))
        p_all = 1.0 / (1.0 + np.exp(-np.clip(Z_all @ w + b, -30, 30)))
        return p_te, p_all, w


def run_default_risk_model() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROC_DIR / "portfolio_master.csv", parse_dates=["origination_date"])

    # Encode categorical underwriting variables cleanly
    df["home_rent"] = (df["home_ownership"] == "Rent").astype(int)
    df["home_own"] = (df["home_ownership"] == "Own").astype(int)
    df["purpose_business"] = (df["loan_purpose"] == "Business Expansion").astype(int)
    df["purpose_personal"] = (df["loan_purpose"] == "Personal").astype(int)
    df["log_income"] = np.log1p(df["annual_income"])

    feature_cols = [
        "credit_score",
        "dti_pct",
        "loan_to_income_ratio",
        "employment_years",
        "interest_rate",
        "tenure_months",
        "log_income",
        "home_rent",
        "home_own",
        "purpose_business",
        "purpose_personal",
    ]

    # Out-of-time validation: Train on 2024 originations, Validate on 2025 originations!
    train_mask = df["origination_date"].dt.year == 2024
    test_mask = df["origination_date"].dt.year == 2025

    X_tr = df.loc[train_mask, feature_cols].to_numpy(dtype=float)
    y_tr = df.loc[train_mask, "defaulted"].to_numpy(dtype=int)
    X_te = df.loc[test_mask, feature_cols].to_numpy(dtype=float)
    y_te = df.loc[test_mask, "defaulted"].to_numpy(dtype=int)
    X_all = df[feature_cols].to_numpy(dtype=float)

    prob_te, prob_all, coefs = _fit_predict_logistic(X_tr, y_tr, X_te, X_all)
    fpr, tpr, auc, ks_stat = _roc_ks(y_te, prob_te)
    gini = 2.0 * auc - 1.0

    # Optimal decision threshold (top ~25% PD flagged for manual underwriting review)
    pred_te = (prob_te >= 0.30).astype(int)
    tp = int(np.sum((y_te == 1) & (pred_te == 1)))
    tn = int(np.sum((y_te == 0) & (pred_te == 0)))
    fp = int(np.sum((y_te == 0) & (pred_te == 1)))
    fn = int(np.sum((y_te == 1) & (pred_te == 0)))

    accuracy = (tp + tn) / max(len(y_te), 1)
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)

    # Risk Decile Lift Table on Out-of-Time Test Set
    test_eval = pd.DataFrame({"actual_default": y_te, "pred_pd": prob_te})
    test_eval["risk_decile"] = pd.qcut(test_eval["pred_pd"].rank(method="first"), 10, labels=range(10, 0, -1)).astype(int)
    deciles = (
        test_eval.groupby("risk_decile")
        .agg(
            loans=("actual_default", "count"),
            defaults=("actual_default", "sum"),
            actual_default_rate_pct=("actual_default", lambda s: round(s.mean() * 100, 2)),
            avg_predicted_pd_pct=("pred_pd", lambda s: round(s.mean() * 100, 2)),
        )
        .reset_index()
        .sort_values("risk_decile")
    )
    deciles["cum_defaults_captured_pct"] = (deciles["defaults"].cumsum() / deciles["defaults"].sum() * 100).round(2)
    deciles.to_csv(PROC_DIR / "risk_decile_lift.csv", index=False)

    # Assign Internal Risk Grades (A = Safest -> E = Highest Risk)
    df["predicted_pd"] = np.round(prob_all, 4)
    df["risk_grade"] = pd.cut(
        df["predicted_pd"],
        bins=[-0.01, 0.08, 0.16, 0.28, 0.45, 1.01],
        labels=["Grade A (Low)", "Grade B (Low-Med)", "Grade C (Medium)", "Grade D (High)", "Grade E (Critical)"],
    )
    df["expected_loss_inr"] = np.round(df["loan_amount"] * 0.70 * df["predicted_pd"] * df["lgd_rate"], 2)

    scored_cols = [
        "loan_id", "borrower_id", "origination_date", "city", "loan_purpose",
        "credit_score", "credit_band", "dti_pct", "loan_amount", "interest_rate",
        "defaulted", "predicted_pd", "risk_grade", "expected_loss_inr",
    ]
    out_df = df[scored_cols].copy()
    out_df["origination_date"] = out_df["origination_date"].dt.strftime("%Y-%m-%d")
    out_df.to_csv(PROC_DIR / "loan_risk_scores.csv", index=False)

    imp_df = pd.DataFrame(
        {"feature": feature_cols, "coefficient": np.round(coefs, 4), "abs_impact": np.round(np.abs(coefs), 4)}
    ).sort_values("abs_impact", ascending=False)
    imp_df.to_csv(PROC_DIR / "default_model_importance.csv", index=False)

    # Visualization
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.suptitle(
        f"Out-of-Time Credit Default Model (ROC-AUC: {auc:.3f} | KS: {ks_stat*100:.1f}% | Gini: {gini:.3f})",
        fontsize=14.5,
        fontweight="bold",
    )

    axes[0].plot(fpr, tpr, color="#2563eb", linewidth=2.5, label=f"Logistic Scorecard (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", label="Random (AUC = 0.500)")
    axes[0].fill_between(fpr, tpr, alpha=0.12, color="#2563eb")
    axes[0].set_title("Out-of-Time ROC Curve (Trained 2024 -> Tested 2025)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    axes[1].bar(deciles["risk_decile"].astype(str), deciles["actual_default_rate_pct"], color="#dc2626", alpha=0.85)
    axes[1].set_title("Actual Default Rate (%) by Risk Decile (Decile 1 = Riskiest)", fontweight="bold")
    axes[1].set_xlabel("Predicted Risk Decile (1 = Highest Risk, 10 = Lowest Risk)")
    axes[1].set_ylabel("Actual Default Rate (%)")
    for idx, r in enumerate(deciles.itertuples()):
        axes[1].text(idx, r.actual_default_rate_pct + 0.9, f"{r.actual_default_rate_pct:.0f}%", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "06_default_model.png", dpi=150)
    plt.close()

    top2_capture = float(deciles[deciles["risk_decile"] == 2]["cum_defaults_captured_pct"].iloc[0])
    critical_count = int((df["risk_grade"] == "Grade E (Critical)").sum())

    summary = {
        "train_loans_2024": int(train_mask.sum()),
        "test_loans_2025": int(test_mask.sum()),
        "roc_auc": round(auc, 4),
        "ks_statistic_pct": round(ks_stat * 100, 2),
        "gini_coefficient": round(gini, 4),
        "accuracy_at_30pct_cutoff": round(accuracy * 100, 2),
        "recall_at_30pct_cutoff": round(recall * 100, 2),
        "precision_at_30pct_cutoff": round(precision * 100, 2),
        "top_2_deciles_default_capture_pct": top2_capture,
        "top_risk_driver": str(imp_df.iloc[0]["feature"]),
        "critical_grade_e_loans": critical_count,
    }

    with open(PROC_DIR / "05_default_model_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Phase 5 - Risk Model] Out-of-Time ROC-AUC: {summary['roc_auc']} | KS: {summary['ks_statistic_pct']}% | "
        f"Top 2 Deciles capture {top2_capture}% of all defaults!"
    )
    return summary


if __name__ == "__main__":
    run_default_risk_model()
