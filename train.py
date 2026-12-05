"""Trains the churn model, compares it with a stronger baseline, and saves everything the app needs.
Run: python train.py           (synthetic customers)
     python train.py --real    (real UCI customers: run data/fetch_uci_customers.py first)"""
import json
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Each dataset has its own columns: the real data has no late deliveries or support tickets, for example.
DATASETS = {
    "Synthetic store (Malaysia)": {
        "csv": "data/customers.csv", "model": "model.joblib", "metrics": "metrics.json",
        "store": "a Malaysian online store", "categorical": ["city"],
        "numeric": ["tenure_months", "orders_last_6m", "days_since_last_order", "avg_order_value_rm", "returns_last_6m",
                    "late_deliveries_last_6m", "support_tickets_last_6m", "used_voucher_pct", "app_user"]},
    "UCI Online Retail II (real, UK)": {
        "csv": "data/uci_customers.csv", "model": "model_real.joblib", "metrics": "metrics_real.json",
        "store": "a UK online gift retailer", "categorical": ["country"],
        "numeric": ["tenure_months", "orders_last_6m", "days_since_last_order", "avg_order_value_gbp",
                    "distinct_products", "returns_last_6m"]},
}


def make_model(numeric, categorical):
    prep = ColumnTransformer([("num", StandardScaler(), numeric),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
    # class_weight="balanced": churners are the minority, so give them more weight while learning.
    return Pipeline([("prep", prep), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))])


def best_threshold(y_true, proba):
    """The default 0.5 cut-off is rarely best. Pick the one with the highest F1."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / (p + r + 1e-9)
    return float(t[np.argmax(f1[:-1])])


def scores(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {"f1": round(f1_score(y, pred), 3), "precision": round(precision_score(y, pred), 3),
            "recall": round(recall_score(y, pred), 3), "roc_auc": round(roc_auc_score(y, proba), 3)}


def train(cfg):
    df = pd.read_csv(cfg["csv"])
    num, cat = cfg["numeric"], cfg["categorical"]
    X, y = df[num + cat], df["churned"]
    # 60% train, 20% validation (to choose the threshold), 20% test (touched once, for the final score).
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=0)

    model = make_model(num, cat).fit(X_train, y_train)
    threshold = best_threshold(y_val, model.predict_proba(X_val)[:, 1])

    # Baseline to beat: a tree model that can learn non-linear patterns.
    gbm = Pipeline([("prep", make_model(num, cat).named_steps["prep"]),
                    ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=0))]).fit(X_train, y_train)
    gbm_threshold = best_threshold(y_val, gbm.predict_proba(X_val)[:, 1])

    metrics = {
        "customers": len(df), "test_rows": len(y_test), "churn_rate": round(float(y.mean()), 3),
        "logistic_regression_default_0.5": scores(y_test, model.predict_proba(X_test)[:, 1], 0.5),
        "logistic_regression_tuned": {**scores(y_test, model.predict_proba(X_test)[:, 1], threshold), "threshold": round(threshold, 3)},
        "gradient_boosting_tuned": {**scores(y_test, gbm.predict_proba(X_test)[:, 1], gbm_threshold), "threshold": round(gbm_threshold, 3)},
    }
    joblib.dump({"model": model, "threshold": threshold}, cfg["model"])
    json.dump(metrics, open(cfg["metrics"], "w"), indent=2)
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(list(DATASETS.values())[1 if "--real" in sys.argv else 0]), indent=2))
