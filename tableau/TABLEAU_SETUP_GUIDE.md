# Tableau Dashboard Setup Guide

All processed tables in `data/processed/` (generated via `python src/run_all.py`) are cleaned and structured for direct import into **Tableau Desktop** or **Tableau Public**.

---

## Step 1: Data Sources to Connect
Import these CSV files from `data/processed/`:
1. `portfolio_master.csv` — main loan & borrower portfolio dataset
2. `vintage_long.csv` — quarterly Vintage MOB delinquency panel
3. `expected_loss_by_band.csv` — Expected Credit Loss (`EL = PD × LGD × EAD`) & stress test scenarios
4. `loan_risk_scores.csv` — scored loans with `risk_grade` and `predicted_pd` (relate on `loan_id`)

---

## Step 2: Tableau Calculated Fields

Create these calculated fields on `portfolio_master.csv`:

```tableau
// 1. Portfolio Default Rate % (NPA Rate)
SUM([Defaulted]) / COUNT([Loan Id])

// 2. Total Disbursed Volume (₹ Crores)
SUM([Loan Amount]) / 10000000

// 3. Total Realized Credit Loss (₹ Crores)
SUM([Realized Loss]) / 10000000

// 4. Loss Severity Ratio (Realized Loss / Total Disbursed)
SUM([Realized Loss]) / SUM([Loan Amount])

// 5. High-DTI Risk Flag
IF [Dti Pct] > 40 THEN "High DTI (>40%)"
ELSEIF [Dti Pct] >= 25 THEN "Moderate DTI (25-40%)"
ELSE "Low DTI (<25%)"
END

// 6. MoM Origination Volume Growth % (Table Calculation)
(ZN(SUM([Loan Amount])) - LOOKUP(ZN(SUM([Loan Amount])), -1))
/ ABS(LOOKUP(ZN(SUM([Loan Amount])), -1))
```

---

## Step 3: 4-Sheet Executive Risk Dashboard Blueprint

| Sheet | Data Source | Layout |
|---|---|---|
| **Sheet 1: KPI Strip** | `portfolio_master.csv` | Text KPIs: Total Disbursed (₹ Cr), Default Rate %, Realized Loss (₹ Cr), Avg APR % |
| **Sheet 2: Credit Band Risk vs Exposure** | `expected_loss_by_band.csv` | Dual-axis chart: Bars = `Total Exposure (₹ Cr)`, Line = `Empirical PD %` |
| **Sheet 3: Vintage Delinquency Heatmap** | `vintage_long.csv` | Rows = `Vintage Quarter`, Columns = `Months on Book`, Color + Label = `AVG(Cumulative Default Rate Pct)` |
| **Sheet 4: Risk Grade & City Drilldown** | `loan_risk_scores.csv` | Stacked bar by `City` colored by `Risk Grade` (`Grade A` → `Grade E`) |

Apply **City**, **Loan Purpose**, and **Origination Quarter** filters across all related sheets for interactive executive exploration.
