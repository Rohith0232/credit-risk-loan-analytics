-- ============================================================================
-- Advanced Credit Risk SQL Analytics (SQLite / PostgreSQL Compatible)
-- Demonstrates: CTEs, Window Functions (LAG, DENSE_RANK, Running Totals,
-- 3-Month Moving Average), Portfolio Concentration & Risk-Adjusted Yield
-- ============================================================================

-- 1. Monthly Origination Volume, Running Portfolio Book, MoM Growth & 3M Rolling Default Rate
-- @name: monthly_portfolio_trend
WITH monthly_book AS (
    SELECT
        origination_month,
        COUNT(*) AS loans_originated,
        ROUND(SUM(loan_amount) / 10000000.0, 2) AS disbursed_cr,
        ROUND(AVG(interest_rate), 2) AS avg_apr_pct,
        ROUND(AVG(defaulted) * 100.0, 2) AS default_rate_pct,
        ROUND(SUM(realized_loss) / 10000000.0, 2) AS realized_loss_cr
    FROM fact_loans
    GROUP BY origination_month
)
SELECT
    origination_month,
    loans_originated,
    disbursed_cr,
    avg_apr_pct,
    default_rate_pct,
    realized_loss_cr,
    ROUND(SUM(disbursed_cr) OVER (ORDER BY origination_month), 2) AS cumulative_disbursed_cr,
    LAG(disbursed_cr, 1) OVER (ORDER BY origination_month) AS prev_month_disbursed_cr,
    ROUND(
        (disbursed_cr - LAG(disbursed_cr, 1) OVER (ORDER BY origination_month)) * 100.0
        / NULLIF(LAG(disbursed_cr, 1) OVER (ORDER BY origination_month), 0),
        2
    ) AS mom_volume_growth_pct,
    ROUND(
        AVG(default_rate_pct) OVER (
            ORDER BY origination_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_3m_default_pct
FROM monthly_book
ORDER BY origination_month;

-- 2. Credit Band Risk-Return Matrix & Portfolio Loss Concentration
-- @name: credit_band_risk_matrix
WITH band_stats AS (
    SELECT
        b.credit_band,
        COUNT(l.loan_id) AS total_loans,
        ROUND(SUM(l.loan_amount) / 10000000.0, 2) AS exposure_cr,
        ROUND(AVG(l.interest_rate), 2) AS avg_apr_pct,
        ROUND(AVG(b.dti_pct), 2) AS avg_dti_pct,
        SUM(l.defaulted) AS defaulted_loans,
        ROUND(AVG(l.defaulted) * 100.0, 2) AS default_rate_pct,
        ROUND(SUM(l.realized_loss) / 10000000.0, 2) AS loss_cr
    FROM fact_loans l
    JOIN dim_borrowers b ON l.borrower_id = b.borrower_id
    GROUP BY b.credit_band
)
SELECT
    credit_band,
    total_loans,
    exposure_cr,
    ROUND(exposure_cr * 100.0 / SUM(exposure_cr) OVER (), 2) AS exposure_share_pct,
    avg_apr_pct,
    avg_dti_pct,
    defaulted_loans,
    default_rate_pct,
    loss_cr,
    ROUND(loss_cr * 100.0 / SUM(loss_cr) OVER (), 2) AS loss_share_pct
FROM band_stats
ORDER BY default_rate_pct DESC;

-- 3. Top 3 Riskiest Loan Purposes Per City (DENSE_RANK Partitioned Window)
-- @name: top_risk_purposes_by_city
WITH city_purpose AS (
    SELECT
        b.city,
        l.loan_purpose,
        COUNT(l.loan_id) AS loans,
        ROUND(SUM(l.loan_amount) / 10000000.0, 2) AS disbursed_cr,
        ROUND(AVG(l.defaulted) * 100.0, 2) AS default_rate_pct,
        ROUND(SUM(l.realized_loss) / 10000000.0, 2) AS loss_cr
    FROM fact_loans l
    JOIN dim_borrowers b ON l.borrower_id = b.borrower_id
    GROUP BY b.city, l.loan_purpose
),
ranked AS (
    SELECT
        *,
        DENSE_RANK() OVER (PARTITION BY city ORDER BY default_rate_pct DESC) AS risk_rank
    FROM city_purpose
)
SELECT
    city,
    risk_rank,
    loan_purpose,
    loans,
    disbursed_cr,
    default_rate_pct,
    loss_cr
FROM ranked
WHERE risk_rank <= 3
ORDER BY city, risk_rank;

-- 4. High-Risk Exposure Ranking by Home Ownership & Tenure Bucket
-- @name: home_tenure_risk_breakdown
SELECT
    b.home_ownership,
    l.tenure_months,
    COUNT(*) AS loans,
    ROUND(AVG(b.credit_score), 0) AS avg_credit_score,
    ROUND(AVG(l.defaulted) * 100.0, 2) AS default_rate_pct,
    ROUND(SUM(l.realized_loss) / 10000000.0, 2) AS realized_loss_cr
FROM fact_loans l
JOIN dim_borrowers b ON l.borrower_id = b.borrower_id
GROUP BY b.home_ownership, l.tenure_months
ORDER BY default_rate_pct DESC;
