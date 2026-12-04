# generates a supervised binary classification dataset
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600

income = rng.integers(18000, 160001, n)
credit_score = rng.integers(300, 851, n)
loan_amount = rng.integers(5000, 250001, n)
employment_years = rng.integers(0, 31, n)
debt_to_income = np.round(rng.uniform(0.05, 0.75, n), 2)
existing_loans = rng.integers(0, 6, n)
dependents = rng.integers(0, 5, n)
employment_type = rng.choice(["salaried", "self_employed"], n, p=[0.72, 0.28])
education = rng.choice(["undergraduate", "graduate", "postgraduate"], n)

loan_to_income = loan_amount / income
score = (
    (credit_score >= 650).astype(int) * 2
    + (loan_to_income <= 2.5).astype(int) * 2
    + (debt_to_income <= 0.40).astype(int) * 2
    + (employment_years >= 2).astype(int)
    + (existing_loans <= 2).astype(int)
    + (income >= 45000).astype(int)
)
probability = 1 / (1 + np.exp(-(score - 5.0)))
approved = (rng.random(n) < probability).astype(int)

df = pd.DataFrame({
    "income": income,
    "credit_score": credit_score,
    "loan_amount": loan_amount,
    "employment_years": employment_years,
    "debt_to_income": debt_to_income,
    "existing_loans": existing_loans,
    "dependents": dependents,
    "employment_type": employment_type,
    "education": education,
    "approved": approved,
})

out = Path(__file__).parent / "data" / "loan_approval.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"Created {len(df)} sample applications: {out}")
print("Approval label counts:")
print(df["approved"].value_counts().rename(index={0: "rejected", 1: "approved"}))
