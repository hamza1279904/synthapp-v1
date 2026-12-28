"""Built-in synthetic demo datasets for testing and exploration."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_loans(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic consumer loan dataset with PII identifiers."""
    rng = np.random.default_rng(seed)

    first_names = [
        "Alice", "Bob", "Charlie", "Diana", "Edward", "Fiona", "George", "Hannah",
        "Ian", "Julia", "Kevin", "Laura", "Marcus", "Nina", "Oliver", "Priya",
        "Quinn", "Rachel", "Samuel", "Tara", "Usman", "Victoria", "William", "Zoe",
    ]
    last_names = [
        "Smith", "Jones", "Taylor", "Brown", "Williams", "Wilson", "Johnson", "Davies",
        "Patel", "Robinson", "Wright", "Thompson", "Evans", "Walker", "White", "Roberts",
        "Green", "Hall", "Wood", "Jackson", "Clarke", "Khan", "Bennett", "Foster",
    ]
    regions = ["London", "Manchester", "Bristol", "Birmingham", "Leeds", "Edinburgh"]
    region_probs = [0.34, 0.20, 0.14, 0.14, 0.10, 0.08]

    customer_ids = [f"CUST-{100000 + i}" for i in range(n)]
    f_idx = rng.integers(0, len(first_names), size=n)
    l_idx = rng.integers(0, len(last_names), size=n)
    names = [f"{first_names[f]} {last_names[l]}" for f, l in zip(f_idx, l_idx)]
    emails = [
        f"{first_names[f].lower()}.{last_names[l].lower()}{i}@example.co.uk"
        for i, (f, l) in enumerate(zip(f_idx, l_idx))
    ]
    phones = [f"+447700{100000 + i:06d}" for i in range(n)]

    chosen_regions = rng.choice(regions, size=n, p=region_probs)
    term_months = rng.choice([12, 24, 36, 48, 60], size=n, p=[0.10, 0.20, 0.35, 0.20, 0.15])

    region_mult = np.where(chosen_regions == "London", 1.28, np.where(chosen_regions == "Bristol", 1.08, 0.95))
    annual_income = np.round(rng.lognormal(mean=10.65, sigma=0.45, size=n) * region_mult, 2)
    loan_amount = np.round(np.clip(annual_income * rng.uniform(0.12, 0.55, size=n), 1500, 120000), 2)
    interest_rate = np.round(
        np.clip(14.5 - (annual_income / 25000.0) + (term_months / 24.0) + rng.normal(0, 1.4, size=n), 3.2, 24.9),
        2,
    )

    base_date = pd.Timestamp("2022-01-01")
    day_offsets = rng.integers(0, 1095, size=n)
    application_date = pd.to_datetime(base_date) + pd.to_timedelta(day_offsets, unit="D")

    logit = -3.2 + 0.12 * interest_rate + 1.8 * (loan_amount / np.maximum(annual_income, 1.0))
    prob_default = 1.0 / (1.0 + np.exp(-logit))
    defaulted = (rng.uniform(0, 1, size=n) < prob_default).astype(int)

    return pd.DataFrame({
        "customer_id": customer_ids,
        "customer_name": names,
        "email": emails,
        "phone": phones,
        "region": chosen_regions,
        "term_months": term_months,
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "application_date": application_date,
        "defaulted": defaulted,
    })
