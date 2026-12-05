"""Run after train.py:  python test_churn.py"""
import json
import joblib
import pandas as pd
from explain import churn_probability, explain, risk_drivers
import importlib.util
from train import DATASETS

SYN = DATASETS["Synthetic store (Malaysia)"]
NUMERIC, CATEGORICAL = SYN["numeric"], SYN["categorical"]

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


def test_uci_churn_labels():
    spec = importlib.util.spec_from_file_location("fetch", "data/fetch_uci_customers.py")
    fetch = importlib.util.module_from_spec(spec); spec.loader.exec_module(fetch)
    tx = pd.DataFrame({
        "Invoice":     ["1", "2", "C3", "4", "5", "6"],
        "StockCode":   ["A", "B", "A", "A", "C", "A"],
        "Quantity":    [2, 1, -1, 1, 4, 1],
        "Price":       [10.0, 5.0, 10.0, 10.0, 2.0, 1.0],
        "Customer ID": [100, 100, 100, 200, 200, None],
        "Country":     ["United Kingdom"] * 5 + ["France"],
        "InvoiceDate": pd.to_datetime(["2011-01-10", "2011-08-01", "2011-08-05", "2011-07-01", "2011-10-01", "2011-08-01"]),
    })
    df = fetch.build_customers(tx, pd.Timestamp("2011-09-10")).set_index("customer_id")
    assert list(df.index) == ["100", "200"]                        # guest (no ID) dropped
    assert df.loc["100", "churned"] == 1 and df.loc["200", "churned"] == 0  # 200 bought after the cutoff
    assert df.loc["100", "returns_last_6m"] == 1 and df.loc["100", "orders_last_6m"] == 1
    assert df.loc["100", "avg_order_value_gbp"] == 12.5           # (20 + 5) / 2 orders; the return isn't counted
    assert df.loc["200", "days_since_last_order"] == 71


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed", name)
