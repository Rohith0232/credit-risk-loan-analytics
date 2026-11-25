"""
Synthetic FinTech Lending Data Generator — Credit Risk & Loan Portfolio Analytics.

Generates 4 realistic banking/lending tables:
  1. borrowers.csv      (25,000 loan applicants across Indian cities)
  2. loans.csv          (25,000 originated loans over 8 quarters with realistic default drivers & raw noise)
  3. repayments.csv     (Monthly repayment & delinquency status 0/30/60/90+ DPD for Vintage Analysis)
  4. ab_offer_test.csv  (8,000 applicants in an interest-rate offer A/B test with default guardrail)
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
SEED = 101


def generate_borrowers_and_loans(rng: np.random.Generator, n_loans: int = 25_000):
    cities = ["Mumbai", "Bengaluru", "Delhi NCR", "Hyderabad", "Chennai", "Pune", "Kolkata", "Ahmedabad"]
    city_probs = [0.20, 0.19, 0.18, 0.14, 0.09, 0.08, 0.06, 0.06]

    purposes = ["Debt Consolidation", "Home Improvement", "Business Expansion", "Personal", "Education", "Medical"]
    purpose_probs = [0.28, 0.20, 0.16, 0.16, 0.11, 0.09]
    purpose_risk = {
        "Debt Consolidation": 0.18,
        "Business Expansion": 0.32,
        "Personal": 0.24,
        "Medical": 0.15,
        "Home Improvement": -0.22,
        "Education": -0.15,
    }

    home_status = ["Rent", "Mortgage", "Own"]
    home_probs = [0.46, 0.34, 0.20]

    borrower_ids = [f"BRW-{i:06d}" for i in range(1, n_loans + 1)]
    loan_ids = [f"LN-{i:06d}" for i in range(1, n_loans + 1)]

    # Credit scores (CIBIL-style 520 - 850)
    credit_score = np.clip(rng.normal(705, 68, size=n_loans), 520, 850).round().astype(int)

    # Annual income in INR (log-normal realistic Indian salaried/self-employed distribution)
    annual_income = np.clip(rng.lognormal(mean=13.55, sigma=0.52, size=n_loans), 240_000, 6_500_000).round(-3)

    employment_years = np.clip(rng.exponential(scale=5.2, size=n_loans), 0, 32).round(1)
    age = np.clip(22 + employment_years + rng.integers(0, 18, size=n_loans), 21, 62).astype(int)
    home = rng.choice(home_status, size=n_loans, p=home_probs)
    city = rng.choice(cities, size=n_loans, p=city_probs)
    purpose = rng.choice(purposes, size=n_loans, p=purpose_probs)

    # Existing debt-to-income ratio (%)
    dti_pct = np.clip(rng.normal(28.5, 11.0, size=n_loans) - (credit_score - 700) * 0.04, 5.0, 68.0).round(2)

    # Loan amount & tenure
    loan_amount = np.clip(annual_income * rng.uniform(0.15, 0.65, size=n_loans), 50_000, 2_500_000).round(-3)
    tenure_months = rng.choice([12, 24, 36, 48, 60], size=n_loans, p=[0.12, 0.24, 0.32, 0.18, 0.14])

    # Risk-based interest rate (%)
    interest_rate = np.clip(
        18.5 - (credit_score - 550) * 0.032 + rng.normal(0, 0.85, size=n_loans),
        8.5,
        24.0,
    ).round(2)

    # Origination dates spanning 2024-01-01 to 2025-12-31 (8 quarters)
    start_ts = pd.Timestamp("2024-01-01")
    offsets = rng.integers(0, 730, size=n_loans)
    origination_dates = start_ts + pd.to_timedelta(offsets, unit="D")

    # True Probability of Default driven by Credit Score, DTI, Loan-to-Income, Employment, Purpose
    lti = loan_amount / annual_income
    p_risk = np.array([purpose_risk[p] for p in purpose])
    home_adj = np.where(home == "Own", -0.28, np.where(home == "Mortgage", -0.10, 0.14))

    logit = (
        -1.55
        - 0.017 * (credit_score - 680)
        + 0.048 * (dti_pct - 28.0)
        + 1.35 * (lti - 0.35)
        - 0.065 * employment_years
        + p_risk
        + home_adj
    )
    true_pd = 1.0 / (1.0 + np.exp(-logit))
    defaulted = (rng.random(n_loans) < true_pd).astype(int)

    # Loss Given Default (LGD): unsecured defaults lose ~55-75%, home/mortgage lower ~35-50%
    lgd_rate = np.where(
        home == "Own",
        rng.uniform(0.35, 0.52, size=n_loans),
        rng.uniform(0.55, 0.78, size=n_loans),
    ).round(3)

    # Exposure at Default (EAD): remaining principal fraction when default occurs
    ead_fraction = np.where(defaulted == 1, rng.uniform(0.45, 0.92, size=n_loans), 0.0)
    exposure_at_default = np.round(loan_amount * ead_fraction, 2)
    realized_loss = np.round(exposure_at_default * lgd_rate, 2)

    # Month on Book (MOB) when default occurred (between month 2 and 12)
    default_mob = np.where(defaulted == 1, rng.integers(2, 13, size=n_loans), 0)

    # Loan status
    loan_status = np.where(
        defaulted == 1,
        "Defaulted (90+ DPD)",
        np.where(rng.random(n_loans) < 0.28, "Fully Paid", "Current"),
    )

    borrowers = pd.DataFrame(
        {
            "borrower_id": borrower_ids,
            "age": age,
            "city": city,
            "annual_income": annual_income,
            "employment_years": employment_years,
            "home_ownership": home,
            "credit_score": credit_score,
            "dti_pct": dti_pct,
        }
    )

    loans = pd.DataFrame(
        {
            "loan_id": loan_ids,
            "borrower_id": borrower_ids,
            "origination_date": origination_dates.strftime("%Y-%m-%d"),
            "loan_purpose": purpose,
            "loan_amount": loan_amount,
            "interest_rate": interest_rate,
            "tenure_months": tenure_months,
            "loan_status": loan_status,
            "defaulted": defaulted,
            "default_mob": default_mob,
            "lgd_rate": lgd_rate,
            "exposure_at_default": exposure_at_default,
            "realized_loss": realized_loss,
        }
    )

    # Inject realistic raw data quality issues + suspicious anomaly records
    # 1. Missing employment_years (~2.5%) & credit_score (~1%)
    borrowers.loc[rng.choice(n_loans, size=int(n_loans * 0.025), replace=False), "employment_years"] = np.nan
    borrowers.loc[rng.choice(n_loans, size=int(n_loans * 0.010), replace=False), "credit_score"] = np.nan
    # 2. Invalid negative income (~0.15%)
    bad_inc = rng.choice(n_loans, size=int(n_loans * 0.0015), replace=False)
    borrowers.loc[bad_inc, "annual_income"] = -borrowers.loc[bad_inc, "annual_income"]
    # 3. Duplicate loan rows (~0.4%)
    dups = loans.sample(n=int(n_loans * 0.004), random_state=SEED)
    loans_raw = pd.concat([loans, dups], ignore_index=True)

    return borrowers, loans_raw, loans


def generate_repayments_vintage(loans_clean: pd.DataFrame) -> pd.DataFrame:
    """Build quarterly vintage summary rows (MOB 1..12) from originated loans."""
    df = loans_clean.copy()
    df["orig_dt"] = pd.to_datetime(df["origination_date"])
    df["vintage_quarter"] = df["orig_dt"].dt.to_period("Q").astype(str)

    # Only include quarters with enough seasoning for clean MOB curves
    rows = []
    max_date = pd.Timestamp("2025-12-31")
    for vq, grp in df.groupby("vintage_quarter"):
        q_start = pd.Period(vq, freq="Q").start_time
        max_mob = min(12, max(1, (max_date.year - q_start.year) * 12 + (max_date.month - q_start.month)))
        total_loans = len(grp)
        total_principal = float(grp["loan_amount"].sum())

        for mob in range(1, max_mob + 1):
            cum_defaults = int(((grp["defaulted"] == 1) & (grp["default_mob"] <= mob)).sum())
            dpd_30_plus = int(((grp["defaulted"] == 1) & (grp["default_mob"] <= mob + 1)).sum())
            rows.append(
                {
                    "vintage_quarter": vq,
                    "months_on_book": mob,
                    "originated_loans": total_loans,
                    "originated_principal": round(total_principal, 2),
                    "cumulative_90dpd_defaults": cum_defaults,
                    "cumulative_30dpd_delinquent": dpd_30_plus,
                    "cumulative_default_rate_pct": round(cum_defaults / total_loans * 100, 2),
                }
            )
    return pd.DataFrame(rows)


def generate_ab_offer_experiment(rng: np.random.Generator, n_per_group: int = 4_000) -> pd.DataFrame:
    """
    A/B Experiment: Pre-Approved Interest Rate Discount (-0.75% APR) for Good/Very Good borrowers.
      - Primary Metric: Loan Offer Acceptance Rate (Control ~24% vs Treatment ~28.5%)
      - Guardrail Metric: 90-Day Default Rate (must NOT spike significantly — both ~6.8%)
    """
    c_accept = rng.binomial(1, 0.240, size=n_per_group)
    t_accept = rng.binomial(1, 0.285, size=n_per_group)

    # Guardrail: default among accepted loans
    c_default = np.where(c_accept == 1, rng.binomial(1, 0.068, size=n_per_group), 0)
    t_default = np.where(t_accept == 1, rng.binomial(1, 0.070, size=n_per_group), 0)

    c_loan_amt = np.where(c_accept == 1, rng.normal(420_000, 95_000, size=n_per_group).clip(100_000, 1_200_000), 0.0)
    t_loan_amt = np.where(t_accept == 1, rng.normal(435_000, 95_000, size=n_per_group).clip(100_000, 1_200_000), 0.0)

    return pd.DataFrame(
        {
            "applicant_id": [f"APP-{i:05d}" for i in range(1, 2 * n_per_group + 1)],
            "experiment_group": ["control"] * n_per_group + ["treatment"] * n_per_group,
            "credit_band": rng.choice(["Good (670-739)", "Very Good (740-799)"], size=2 * n_per_group, p=[0.6, 0.4]),
            "offer_accepted": np.concatenate([c_accept, t_accept]),
            "defaulted_90dpd": np.concatenate([c_default, t_default]),
            "disbursed_amount": np.round(np.concatenate([c_loan_amt, t_loan_amt]), 2),
        }
    )


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("[1/3] Generating borrowers & loans datasets...")
    borrowers, loans_raw, loans_clean_ref = generate_borrowers_and_loans(rng, n_loans=25_000)
    borrowers.to_csv(RAW_DIR / "borrowers.csv", index=False)
    loans_raw.to_csv(RAW_DIR / "loans.csv", index=False)
    print(f"      -> Saved {len(borrowers):,} borrowers and {len(loans_raw):,} raw loan records")

    print("[2/3] Generating quarterly vintage delinquency panel...")
    vintage = generate_repayments_vintage(loans_clean_ref)
    vintage.to_csv(RAW_DIR / "vintage_repayments.csv", index=False)
    print(f"      -> Saved {len(vintage):,} vintage-MOB tracking rows")

    print("[3/3] Generating interest-rate offer A/B experiment dataset...")
    ab = generate_ab_offer_experiment(rng, n_per_group=4_000)
    ab.to_csv(RAW_DIR / "ab_offer_test.csv", index=False)
    print(f"      -> Saved {len(ab):,} experiment applicants")
    print("Credit risk data generation complete!")


if __name__ == "__main__":
    main()
