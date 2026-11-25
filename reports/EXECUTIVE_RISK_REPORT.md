# Executive Credit Risk & Loan Portfolio Report

> Auto-generated from verified pipeline execution on `data/credit_risk.db` and `data/processed/`.

---

## 1. Portfolio Health & Data Quality Audit
- **Clean Loan Portfolio:** 24,963 originated loans (cleaned from 25,100 raw records: removed 100 duplicate loan IDs, 37 negative-income records; imputed 625 missing employment durations & 250 missing credit scores)
- **Total Disbursed Volume:** **₹880.9 Crores** (Average APR: 13.55%)
- **Portfolio 90+ DPD Default Rate:** **17.12%**
- **Total Realized Credit Loss:** **₹67.88 Crores**
- **Underwriting Anomalies Flagged:** 74 high-risk outlier applications (LTI > 0.55 + DTI > 45% + Credit Score < 630)

![Portfolio EDA](figures/01_portfolio_eda.png)

---

## 2. Advanced SQL Risk Concentration
- **Highest-Risk Credit Band:** `Poor (<600)` — **58.3%** default rate, generating **20.11%** of total portfolio losses from only **5.99%** of exposure.
- Full SQL outputs exported to `reports/tables/`:
  - `sql_monthly_portfolio_trend.csv` (Running Book, MoM Growth %, 3M Rolling Default Rate)
  - `sql_credit_band_risk_matrix.csv` (Exposure Share vs Loss Share)
  - `sql_top_risk_purposes_by_city.csv` (`DENSE_RANK` top 3 riskiest loan purposes per city)

---

## 3. Vintage Analysis & Expected Credit Loss (`EL = PD × LGD × EAD`)
- **Average MOB-12 Cumulative Default Rate:** 16.89%
- **Subprime Risk Concentration:** Poor + Fair borrowers represent **30.08%** of loans but drive **63.88%** of Expected Credit Loss.
- **Macro Stress Testing Results:**
  - **Baseline Expected Loss:** ₹65.2 Cr
  - **Moderate Recession (+2% PD Shock):** ₹72.84 Cr
  - **Severe Recession (+5% PD Shock):** ₹84.29 Cr

![Vintage Heatmap](figures/03_vintage_heatmap.png)
![Expected Loss & Stress Test](figures/04_expected_loss_stress.png)

---

## 4. Interest-Rate Offer A/B Test (With Default Guardrail)
- **Primary Metric (Offer Acceptance Rate):** Control **24.1%** → Treatment **28.8%** (**+19.5% relative lift**, 95% CI: [2.77%, 6.63%], `p = 2e-06`)
- **Guardrail Metric (90-Day Default Rate):** Control 6.33% vs Treatment 6.16% (`p = 0.8761` → statistically unchanged, Guardrail Passed ✅)
- **Incremental Disbursed Volume:** **+₹9.15 Crores** in test cohort alone
- **Decision:** **SHIP Offer (Primary Win + Guardrail Safe)**

![A/B Offer Experiment](figures/05_ab_offer_test.png)

---

## 5. Out-of-Time Credit Default Scorecard (PD Model)
- **Validation Setup:** Trained on 12,465 loans (2024) → Evaluated out-of-time on 12,498 loans (2025)
- **Discrimination Power:** **ROC-AUC = 0.817** · **KS Statistic = 48.31%** · **Gini = 0.6341**
- **Operational Impact:** The riskiest **20% of scored applications (Top 2 Deciles)** capture **54.78%** of all defaults!
- **Top Predictive Driver:** `credit_score`
- **Critical Grade-E Loans Flagged:** 2,177 loans exported to `data/processed/loan_risk_scores.csv`

![Default Risk Model](figures/06_default_model.png)

---

## 6. Actionable Underwriting Recommendations
1. **Tighten underwriting cutoff on `Poor (<600)` & `High-DTI (>45%)` applications** — cuts disproportionate Expected Loss while preserving >80% of healthy volume.
2. **Roll out the `-0.75% APR` Pre-Approved Offer to Prime/Near-Prime borrowers** — proven +19.5% conversion lift with zero default guardrail degradation.
3. **Route Grade D & E scored loans (top 2 deciles) to manual income/collateral verification** — intercepts 54.78% of defaults upfront.
4. **Provision ₹72.84 Cr capital reserve** to safely absorb a +2% macro default shock.
