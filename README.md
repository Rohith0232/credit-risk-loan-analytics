# FinTech Credit Risk & Loan Portfolio Analytics

An end-to-end **Banking & FinTech Data Analytics project** analyzing **24,963 originated loans (`₹880.9 Cr` portfolio)** to quantify default drivers, measure **Expected Credit Loss (`EL = PD × LGD × EAD`)**, validate an interest-rate discount via **A/B testing with a default guardrail**, and score future loan defaults using an **out-of-time PD model**.

---

## Key Highlights & Verified Results

| Analytics Pillar | Method / Tooling | Verified Result |
|---|---|---|
| **Data Cleaning & EDA** | Python (`Pandas`, `NumPy`), Star Schema (`SQLite`) | `24,963` clean loans (`₹880.9 Cr` disbursed) · `17.12%` 90+ DPD default rate · `₹67.88 Cr` realized loss |
| **Advanced SQL Analytics** | CTEs, Window Functions (`LAG`, `DENSE_RANK`, 3M rolling avg), BigQuery SQL | Running portfolio book, MoM growth %, Credit Band Loss Concentration, top-3 riskiest purposes per city |
| **Vintage & Expected Loss** | Quarterly MOB (1–12) Curves · Basel `PD × LGD × EAD` · Stress Testing | MOB-12 avg default `16.89%` · Baseline EL **`₹65.2 Cr`** → Severe Recession (+5% PD) **`₹84.29 Cr`** |
| **Interest-Rate A/B Experiment** | Two-Proportion Z-Test, Chi-Square, 95% CI + Default Guardrail | Acceptance **`24.1% → 28.8%` (+19.5% lift, `p < 0.001`)** · 90-day default guardrail **`p = 0.88` (Safe)** → **Ship** |
| **Out-of-Time PD Scorecard** | Standardized Logistic Regression (Trained `2024` → Tested `2025`) | **ROC-AUC `0.817`** · **KS Statistic `48.31%`** · Top 20% riskiest loans capture **`54.78%` of all defaults** |

---

## Visual Overview

### Portfolio Risk Drivers & Vintage Delinquency
![Portfolio EDA](reports/figures/01_portfolio_eda.png)
![Quarterly Vintage Heatmap](reports/figures/03_vintage_heatmap.png)

### Expected Loss Stress Testing & A/B Offer Guardrail
![Expected Loss & Stress Test](reports/figures/04_expected_loss_stress.png)
![A/B Offer Experiment](reports/figures/05_ab_offer_test.png)

### Out-of-Time Credit Default Scorecard
![Default Risk Model](reports/figures/06_default_model.png)

---

## Architecture & Workflow

```mermaid
flowchart LR
    A["Raw Lending Tables\n(Borrowers, Loans, Vintage, A/B)"] --> B["Phase 1: Cleaning & Ratios\n(DTI, LTI, EMI, Anomalies)"]
    B --> C["SQLite Star Schema\n(credit_risk.db)"]
    C --> D["Phase 2: Advanced SQL\n(CTEs, LAG, DENSE_RANK, Rolling 3M)"]
    B --> E["Phase 3: Vintage & Expected Loss\n(EL = PD x LGD x EAD + Stress Tests)"]
    B --> F["Phase 4: A/B Offer Test\n(Z-Test + Default Guardrail)"]
    B --> G["Phase 5: Out-of-Time PD Model\n(ROC-AUC, KS Stat, Risk Deciles)"]
    D & E & F & G --> H["Dashboards & Report\n(Streamlit, Tableau Guide, Executive Report)"]
```

---

## Project Structure

```
credit-risk-loan-analytics/
├── src/
│   ├── generate_data.py                # Generates 25K borrowers/loans, quarterly vintage panel & 8K A/B offer experiment
│   ├── 01_cleaning_eda.py              # Cleaning, DTI/LTI/EMI engineering, anomaly flagging, SQLite Star Schema
│   ├── 02_sql_risk_analytics.py        # Executes CTE & Window Function queries against credit_risk.db
│   ├── 03_vintage_and_expected_loss.py # Vintage delinquency heatmap + EL (PD x LGD x EAD) + macro stress tests
│   ├── 04_ab_offer_testing.py          # Two-Proportion Z-Test & Chi-Square + Default Guardrail verification
│   ├── 05_default_risk_model.py        # Out-of-time (2024 -> 2025) PD scorecard (ROC-AUC, KS, Risk Grades A-E)
│   └── run_all.py                      # Master runner -> runs all 5 phases + builds EXECUTIVE_RISK_REPORT.md
├── sql/
│   ├── risk_analytics.sql              # SQLite / PostgreSQL CTE & Window Function queries
│   └── bigquery_risk.sql               # Google BigQuery Standard SQL queries
├── dashboard/
│   └── app.py                          # Interactive Streamlit + Plotly Risk Dashboard
├── tableau/
│   └── TABLEAU_SETUP_GUIDE.md          # Tableau Public dashboard blueprint & Calculated Fields
├── tests/
│   └── test_pipeline.py                # Automated data quality & risk model verification tests
├── reports/
│   ├── EXECUTIVE_RISK_REPORT.md        # Auto-generated executive risk brief with computed metrics
│   ├── figures/                        # High-resolution PNG charts
│   └── tables/                         # SQL analytical CSV outputs
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate datasets & run all 5 analytics phases end-to-end
python src/run_all.py

# 3. Verify data integrity & risk metrics (6 automated checks)
python tests/test_pipeline.py

# 4. Launch the interactive Streamlit Risk Dashboard
streamlit run dashboard/app.py
```

For Tableau integration, follow [`tableau/TABLEAU_SETUP_GUIDE.md`](tableau/TABLEAU_SETUP_GUIDE.md) using the clean CSVs generated in `data/processed/`.

---

## Tech Stack & Analytical Skills
- **Languages & Libraries:** Python, SQL, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Scikit-learn, Statsmodels, SciPy
- **SQL & Warehousing:** CTEs, Window Functions (`LAG`, `DENSE_RANK`, Running Totals, 3-Month Rolling Averages), Star Schema, Google BigQuery
- **Risk & Experimentation:** Vintage Analysis (MOB / 90+ DPD), Expected Credit Loss (`EL = PD × LGD × EAD`), Stress Testing, A/B Testing (Z-Test, Chi-Square, 95% CI, Guardrail Metrics), Out-of-Time Logistic Regression, ROC-AUC, KS Statistic, Decile Lift
- **BI & Delivery:** Streamlit, Tableau, Executive Risk Reporting
