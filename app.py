import json
import os
import joblib
import pandas as pd
import streamlit as st
from explain import churn_probability, explain, risk_drivers
from train import CATEGORICAL, NUMERIC

st.set_page_config(page_title="Churn Predictor", page_icon="🛒", layout="wide")
st.title("🛒 Customer Churn Predictor + AI Explanations")
st.caption("Predicts which online-store customers may stop buying, explains why, and suggests what to do.")

if not os.path.exists("model.joblib"):
    st.error("No trained model yet. Run `python train.py` first.")
    st.stop()
bundle = joblib.load("model.joblib")
metrics = json.load(open("metrics.json"))
df = pd.read_csv("data/customers.csv")
df["risk"] = bundle["model"].predict_proba(df[NUMERIC + CATEGORICAL])[:, 1]

m = metrics["logistic_regression_tuned"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("F1 (test set)", m["f1"]); c2.metric("Precision", m["precision"])
c3.metric("Recall", m["recall"]); c4.metric("ROC AUC", m["roc_auc"])
with st.expander("Model comparison"):
    st.json(metrics)

st.subheader("Highest-risk customers")
top = df.sort_values("risk", ascending=False).head(50)
st.dataframe(top[["customer_id", "risk", "days_since_last_order", "orders_last_6m", "late_deliveries_last_6m",
                  "support_tickets_last_6m", "city"]].style.format({"risk": "{:.0%}"}), hide_index=True)

st.subheader("Explain one customer")
cid = st.selectbox("Customer", top["customer_id"])
customer = df.loc[df["customer_id"] == cid, NUMERIC + CATEGORICAL].iloc[0].to_dict()
p = churn_probability(bundle, customer)
drivers = risk_drivers(bundle, customer)
left, right = st.columns(2)
left.write("**Top risk drivers** (from the model's own coefficients)")
left.table(pd.DataFrame(drivers))
with right, st.spinner("Writing explanation..."):
    st.info(explain(customer, p, drivers))
