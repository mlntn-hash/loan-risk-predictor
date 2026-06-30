import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

credit_score = rng.normal(680, 70, N).clip(300, 850)
print(credit_score[:10])
print(credit_score.min(), credit_score.max())

employment_years = rng.exponential(5, N).clip(0, 35)
print(employment_years[:10])

has_bankruptcy = rng.binomial(1, 0.06, N)
print(has_bankruptcy[:10])

num_late_payments_2y = rng.poisson(0.6, N)
print(num_late_payments_2y[:10])

annual_income = rng.lognormal(mean=11.2, sigma=0.4, size=N).clip(20000, 400000)
print(annual_income[:10])

loan_amount = ((annual_income * rng.uniform(2.5, 4.5, N)).clip(50000, 900000))
print(loan_amount[:10])

property_value = loan_amount / rng.uniform(0.6, 0.9, N)
ltv = (loan_amount / property_value * 100).clip(40, 100)
print(property_value[:10])
print(ltv[:10])

dti = (
    rng.normal(34, 10, N)
    - (annual_income - 70000) / 10000 * 0.4
    + num_late_payments_2y * 1.5
).clip(5, 65)
print(dti[:10])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))

z = (
    -4.0
    - 0.035 * (credit_score - 680)
    + 0.08 * (dti - 34)
    + 0.05 * (ltv - 70)
    + 1.8 * has_bankruptcy
    + 0.5 * num_late_payments_2y
    - 0.06 * employment_years
    + rng.normal(0, 0.3, N)
)
p_default = sigmoid(z)
default = rng.binomial(1, p_default)

print("Default rate:", default.mean())

if __name__ == "__main__":
    df = pd.DataFrame({
        "credit_score": credit_score.round(0).astype(int),
        "annual_income": annual_income.round(0).astype(int),
        "loan_amount": loan_amount.round(0).astype(int),
        "dti": dti.round(1),
        "ltv": ltv.round(1),
        "employment_years": employment_years.round(1),
        "has_bankruptcy": has_bankruptcy,
        "num_late_payments_2y": num_late_payments_2y,
        "default": default,
    })
    df.to_csv("data/data.csv", index=False)
    print(f"Saving {len(df)} rows to data.cvs")
    print(f"Default rate: {df['default'].mean():.1%}")
    print(df.head())