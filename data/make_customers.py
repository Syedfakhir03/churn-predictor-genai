"""Builds data/customers.csv: SYNTHETIC customers of an online store in Malaysia.
Churn ('did not buy again in the next 90 days') is driven by realistic causes plus noise,
so a model has a real but imperfect signal to learn. Run: python data/make_customers.py"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 5000
df = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
    "tenure_months": rng.integers(1, 48, n),
    "orders_last_6m": rng.poisson(4, n),
    "days_since_last_order": rng.exponential(35, n).round().astype(int) + 1,
    "avg_order_value_rm": rng.gamma(4, 30, n).round(2),
    "returns_last_6m": rng.poisson(0.4, n),
    "late_deliveries_last_6m": rng.poisson(0.6, n),
    "support_tickets_last_6m": rng.poisson(0.5, n),
    "used_voucher_pct": rng.uniform(0, 1, n).round(2),
    "app_user": rng.choice([0, 1], n, p=[0.45, 0.55]),
    "city": rng.choice(["Kuala Lumpur", "Selangor", "Johor", "Penang", "Sabah", "Sarawak"], n),
})
# The "true" churn story (unknown to the model): long gaps, few orders, bad experiences -> leave.
logit = (-1.2
         + 0.025 * df["days_since_last_order"]
         - 0.35 * df["orders_last_6m"]
         + 0.45 * df["late_deliveries_last_6m"]
         + 0.35 * df["support_tickets_last_6m"]
         + 0.30 * df["returns_last_6m"]
         - 0.02 * df["tenure_months"]
         - 0.5 * df["app_user"]
         + 0.8 * (df["used_voucher_pct"] > 0.8)       # deal hunters leave when deals stop
         + rng.normal(0, 1.0, n))                       # noise: people are unpredictable
df["churned"] = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-logit))).astype(int)
df.to_csv("data/customers.csv", index=False)
print(f"Wrote data/customers.csv: {n} customers, churn rate {df['churned'].mean():.1%}")
