-- ============================================================================
-- Google BigQuery Standard SQL — Credit Risk Warehouse Queries
-- Ready for BigQuery Console (adapt dataset prefix `your_project.credit_risk`)
-- ============================================================================

-- 1. Quarterly Vintage Cumulative Default Curve in BigQuery SQL
WITH vintage_base AS (
    SELECT
        FORMAT_DATE('%Y-Q%Q', origination_date) AS vintage_quarter,
        loan_id,
        defaulted,
        default_mob
    FROM `your_project.credit_risk.fact_loans`
),
mob_grid AS (
    SELECT mob FROM UNNEST(GENERATE_ARRAY(1, 12)) AS mob
)
SELECT
    v.vintage_quarter,
    m.mob AS months_on_book,
    COUNT(DISTINCT v.loan_id) AS originated_loans,
    COUNTIF(v.defaulted = 1 AND v.default_mob <= m.mob) AS cum_defaults,
    ROUND(
        SAFE_DIVIDE(
            COUNTIF(v.defaulted = 1 AND v.default_mob <= m.mob),
            COUNT(DISTINCT v.loan_id)
        ) * 100,
        2
    ) AS cumulative_default_rate_pct
FROM vintage_base v
CROSS JOIN mob_grid m
GROUP BY v.vintage_quarter, m.mob
ORDER BY v.vintage_quarter, m.mob;

-- 2. Expected Credit Loss (EL = PD * LGD * EAD) Summary by Credit Band
SELECT
    b.credit_band,
    COUNT(l.loan_id) AS loans,
    ROUND(AVG(l.defaulted) * 100, 2) AS empirical_pd_pct,
    ROUND(AVG(l.lgd_rate) * 100, 2) AS avg_lgd_pct,
    ROUND(SUM(l.loan_amount) / 1e7, 2) AS total_ead_cr,
    ROUND(SUM(l.loan_amount * l.lgd_rate * AVG(l.defaulted) OVER (PARTITION BY b.credit_band)) / 1e7, 2) AS expected_loss_cr
FROM `your_project.credit_risk.fact_loans` l
JOIN `your_project.credit_risk.dim_borrowers` b
  ON l.borrower_id = b.borrower_id
GROUP BY b.credit_band, l.loan_amount, l.lgd_rate, l.defaulted;
