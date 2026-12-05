import json
import os
import joblib
import pandas as pd
import streamlit as st
from explain import churn_probability, explain, risk_drivers
from train import DATASETS

st.set_page_config(page_title="Churn Predictor", page_icon="🛒", layout="wide")
st.title("🛒 Customer Churn Predictor + AI Explanations")
st.caption("Predicts which online-store customers may stop buying in the next 90 days, explains why, and suggests what to do.")

name = st.radio("Dataset", list(DATASETS), horizontal=True)
cfg = DATASETS[name]
if not os.path.exists(cfg["model"]):
    steps = "`python data/fetch_uci_customers.py` and then `python train.py --real`" if "real" in name else "`python train.py`"
    st.warning(f"No trained model for this dataset yet. Run {steps}, then reload.")
    st.stop()
features = cfg["numeric"] + cfg["categorical"]
bundle = joblib.load(cfg["model"])
metrics = json.load(open(cfg["metrics"]))
df = pd.read_csv(cfg["csv"], dtype={"customer_id": str})
df["risk"] = bundle["model"].predict_proba(df[features])[:, 1]

m = metrics["logistic_regression_tuned"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("F1 (test set)", m["f1"]); c2.metric("Precision", m["precision"])
c3.metric("Recall", m["recall"]); c4.metric("ROC AUC", m["roc_auc"])
with st.expander("Model comparison"):
    st.json(metrics)

st.subheader("Highest-risk customers")
top = df.sort_values("risk", ascending=False).head(50)
st.dataframe(top[["customer_id", "risk"] + features].style.format({"risk": "{:.0%}"}), hide_index=True)

st.subheader("Explain one customer")
cid = st.selectbox("Customer", top["customer_id"])
customer = df.loc[df["customer_id"] == cid, features].iloc[0].to_dict()
p = churn_probability(bundle, customer)
drivers = risk_drivers(bundle, customer)
left, right = st.columns(2)
left.write("**Top risk drivers** (from the model's own coefficients)")
left.table(pd.DataFrame(drivers))
with right, st.spinner("Writing explanation..."):
    st.info(f"**{name}**\n\n" + explain(customer, p, drivers, cfg["store"]))
