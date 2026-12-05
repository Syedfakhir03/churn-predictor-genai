"""Run after train.py:  python test_churn.py"""
import json
import joblib
import pandas as pd
from explain import churn_probability, explain, risk_drivers
from train import NUMERIC, CATEGORICAL

bundle = joblib.load("model.joblib")
base = pd.read_csv("data/customers.csv")[NUMERIC + CATEGORICAL].iloc[0].to_dict()


def test_model_beats_guessing():
    assert json.load(open("metrics.json"))["logistic_regression_tuned"]["roc_auc"] > 0.7


def test_bad_experience_raises_risk():
    happy = {**base, "days_since_last_order": 5, "late_deliveries_last_6m": 0, "orders_last_6m": 8}
    unhappy = {**base, "days_since_last_order": 120, "late_deliveries_last_6m": 4, "orders_last_6m": 0}
    assert churn_probability(bundle, unhappy) > churn_probability(bundle, happy)


def test_drivers_name_the_problem():
    unhappy = {**base, "days_since_last_order": 150, "late_deliveries_last_6m": 1}
    assert risk_drivers(bundle, unhappy)[0]["feature"] == "days since last order"


def test_explain_works_without_api_key():
    import os; os.environ.pop("GEMINI_API_KEY", None)
    assert "Churn risk 80%" in explain(base, 0.8, [])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed", name)
