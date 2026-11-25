"""
Interactive FinTech Credit Risk & Loan Portfolio Dashboard (Streamlit + Plotly).

Run with:
    streamlit run dashboard/app.py
"""

from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
TABLE_DIR = BASE_DIR / "reports" / "tables"

st.set_page_config(
    page_title="Credit Risk & Loan Portfolio Analytics",
    page_icon="🏦",
    layout="wide",
)


@st.cache_data
def load_data():
    portfolio = pd.read_csv(PROC_DIR / "portfolio_master.csv", parse_dates=["origination_date"])
    vintage = pd.read_csv(PROC_DIR / "vintage_matrix.csv", index_col=0)
    el_band = pd.read_csv(PROC_DIR / "expected_loss_by_band.csv")
    stress = pd.read_csv(PROC_DIR / "stress_test_summary.csv")
    ab_sum = json.loads((PROC_DIR / "04_ab_offer_summary.json").read_text(encoding="utf-8"))
    ab_tbl = pd.read_csv(PROC_DIR / "ab_offer_summary.csv")
    scores = pd.read_csv(PROC_DIR / "loan_risk_scores.csv")
    deciles = pd.read_csv(PROC_DIR / "risk_decile_lift.csv")
    model_sum = json.loads((PROC_DIR / "05_default_model_summary.json").read_text(encoding="utf-8"))
    sql_monthly = pd.read_csv(TABLE_DIR / "sql_monthly_portfolio_trend.csv")
    return portfolio, vintage, el_band, stress, ab_sum, ab_tbl, scores, deciles, model_sum, sql_monthly


def main():
    st.title("🏦 FinTech Credit Risk & Loan Portfolio Analytics")
    st.caption("End-to-End Risk Analytics | Advanced SQL · Vintage Curves · Expected Loss (PD × LGD × EAD) · A/B Guardrails · PD Scorecard")

    if not (PROC_DIR / "portfolio_master.csv").exists():
        st.error("Run `python src/run_all.py` first to generate portfolio datasets.")
        return

    portfolio, vintage, el_band, stress, ab_sum, ab_tbl, scores, deciles, model_sum, sql_monthly = load_data()

    st.sidebar.header("🔎 Portfolio Filters")
    cities = sorted(portfolio["city"].unique().tolist())
    purposes = sorted(portfolio["loan_purpose"].unique().tolist())

    sel_cities = st.sidebar.multiselect("City", cities, default=cities)
    sel_purposes = st.sidebar.multiselect("Loan Purpose", purposes, default=purposes)

    f = portfolio[portfolio["city"].isin(sel_cities) & portfolio["loan_purpose"].isin(sel_purposes)]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Disbursed", f"₹{f['loan_amount'].sum() / 1e7:.2f} Cr")
    k2.metric("Active / Originated Loans", f"{len(f):,}")
    k3.metric("90+ DPD Default Rate", f"{f['defaulted'].mean() * 100:.2f}%" if len(f) else "0%")
    k4.metric("Realized Credit Loss", f"₹{f['realized_loss'].sum() / 1e7:.2f} Cr")

    t1, t2, t3, t4 = st.tabs(
        ["📊 Portfolio & SQL", "🔥 Vintage & Expected Loss", "🧪 Interest Offer A/B Test", "🎯 PD Scorecard & Risk Grades"]
    )

    with t1:
        c1, c2 = st.columns(2)
        band_order = ["Poor (<600)", "Fair (600-669)", "Good (670-739)", "Very Good (740-799)", "Excellent (800+)"]
        b_df = (
            f.groupby("credit_band")["defaulted"]
            .mean()
            .reindex(band_order)
            .mul(100)
            .reset_index(name="default_rate_pct")
        )
        c1.plotly_chart(
            px.bar(b_df, x="credit_band", y="default_rate_pct", color="default_rate_pct",
                   color_continuous_scale="RdYlGn_r", title="Default Rate (%) by Credit Score Band", text_auto=".1f"),
            use_container_width=True,
        )

        p_df = (
            f.groupby("loan_purpose")
            .agg(default_rate_pct=("defaulted", lambda s: s.mean() * 100), exposure_cr=("loan_amount", lambda s: s.sum() / 1e7))
            .reset_index()
            .sort_values("default_rate_pct", ascending=False)
        )
        c2.plotly_chart(
            px.bar(p_df, x="loan_purpose", y="default_rate_pct", color="exposure_cr",
                   title="Default Rate (%) by Loan Purpose", text_auto=".1f"),
            use_container_width=True,
        )

        st.subheader("SQL Window Function Trend (Running Book, MoM Growth & 3M Rolling Default Rate)")
        st.dataframe(sql_monthly.tail(12), use_container_width=True)

    with t2:
        st.subheader("Quarterly Vintage Delinquency Matrix (Cumulative 90+ DPD %)")
        fig_v = px.imshow(
            vintage, text_auto=".1f", color_continuous_scale="YlOrRd",
            labels={"x": "Months on Book (MOB)", "y": "Origination Quarter", "color": "Default %"},
        )
        st.plotly_chart(fig_v, use_container_width=True)

        c1, c2 = st.columns(2)
        c1.plotly_chart(
            px.bar(el_band, x="credit_band", y=["expected_loss_base_cr", "stress_moderate_el_cr", "stress_severe_el_cr"],
                   barmode="group", title="Expected Loss by Band Under Macro Stress (₹ Cr)"),
            use_container_width=True,
        )
        c2.plotly_chart(
            px.bar(stress, x="scenario", y="total_expected_loss_cr", color="scenario",
                   title="Total Portfolio Expected Loss Scenarios (₹ Cr)", text_auto=".1f"),
            use_container_width=True,
        )

    with t3:
        st.subheader("Pre-Approved -0.75% APR Offer Experiment")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Control Acceptance", f"{ab_sum['control_acceptance_pct']}%")
        a2.metric("Treatment Acceptance", f"{ab_sum['treatment_acceptance_pct']}%", f"+{ab_sum['relative_lift_pct']}% lift")
        a3.metric("Primary p-value", f"{ab_sum['p_value_primary']}")
        a4.metric("Default Guardrail p-value", f"{ab_sum['p_value_guardrail']} (Safe ✅)")
        st.dataframe(ab_tbl, use_container_width=True)

    with t4:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Out-of-Time ROC-AUC", f"{model_sum['roc_auc']}")
        m2.metric("KS Statistic", f"{model_sum['ks_statistic_pct']}%")
        m3.metric("Top 2 Deciles Default Capture", f"{model_sum['top_2_deciles_default_capture_pct']}%")
        m4.metric("Critical Grade-E Loans", f"{model_sum['critical_grade_e_loans']:,}")

        st.plotly_chart(
            px.bar(deciles, x="risk_decile", y="actual_default_rate_pct", text_auto=".1f",
                   title="Out-of-Time Default Rate (%) by Predicted Risk Decile (1 = Riskiest)"),
            use_container_width=True,
        )

        sc_f = scores[scores["city"].isin(sel_cities) & scores["loan_purpose"].isin(sel_purposes)]
        st.subheader("Highest-Risk Loan Queue (Manual Underwriting Review)")
        st.dataframe(sc_f.sort_values("predicted_pd", ascending=False).head(50), use_container_width=True)


if __name__ == "__main__":
    main()
