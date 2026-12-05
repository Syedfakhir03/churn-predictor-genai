import json
import os
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from explain import READABLE, churn_probability, explain, risk_drivers
from train import DATASETS

st.set_page_config(page_title="Churn Predictor", page_icon="🛒", layout="wide")
st.title("🛒 Customer Churn Predictor + AI Explanations")
st.caption("Which customers may stop buying in the next 90 days, why, and what to do about it.")

with st.sidebar:
    st.header("⚙️ Settings")
    name = st.radio("Dataset", list(DATASETS))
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
with st.sidebar:
    cut = st.slider("Flag customers with risk above", 0.0, 1.0, round(bundle["threshold"], 2), 0.01,
                    help="Starts at the threshold tuned on the validation set. Lower = catch more churners, more false alarms.")
at_risk = df[df["risk"] >= cut]

m = metrics["logistic_regression_tuned"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Customers", f"{len(df):,}")
c2.metric("Flagged at risk", f"{len(at_risk):,}", f"{len(at_risk) / len(df):.0%} of customers", delta_color="off")
c3.metric("F1 (test set)", m["f1"])
c4.metric("Recall", m["recall"])
c5.metric("ROC AUC", m["roc_auc"])

tab_overview, tab_customer, tab_model = st.tabs(["📊 Overview", "🔍 Explain a customer", "🧪 Model"])

with tab_overview:
    left, right = st.columns(2)
    left.subheader("Risk distribution")
    left.altair_chart(alt.Chart(df.assign(flag=(df["risk"] >= cut).map({True: "Flagged", False: "Not flagged"}))).mark_bar().encode(
        x=alt.X("risk:Q", bin=alt.Bin(maxbins=30), title="Predicted churn risk"), y=alt.Y("count():Q", title="Customers"),
        color=alt.Color("flag:N", scale=alt.Scale(domain=["Flagged", "Not flagged"], range=["#ff4b8b", "#4c78a8"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("count():Q", title="Customers")]).properties(height=300)
        + alt.Chart(pd.DataFrame({"x": [cut]})).mark_rule(color="white", strokeDash=[4, 4]).encode(x="x:Q"), width="stretch")
    group = cfg["categorical"][0]
    right.subheader(f"Average risk by {group}")
    right.altair_chart(alt.Chart(df).mark_bar(color="#ff4b8b").encode(
        x=alt.X("mean(risk):Q", title="Average risk", axis=alt.Axis(format="%")), y=alt.Y(f"{group}:N", sort="-x", title=None),
        tooltip=[f"{group}:N", alt.Tooltip("mean(risk):Q", format=".0%"), alt.Tooltip("count():Q", title="Customers")])
        .properties(height=300), width="stretch")
    st.subheader(f"Customers above {cut:.0%} risk")
    st.dataframe(at_risk.sort_values("risk", ascending=False)[["customer_id", "risk"] + features],
                 column_config={"risk": st.column_config.ProgressColumn("risk", format="percent", min_value=0, max_value=1)},
                 hide_index=True, width="stretch", height=320)

with tab_customer:
    top = df.sort_values("risk", ascending=False).head(50)
    cid = st.selectbox("Customer (50 highest risk)", top["customer_id"])
    customer = df.loc[df["customer_id"] == cid, features].iloc[0].to_dict()
    st.write("**What if?** Change this customer's numbers and watch the risk move.")
    cols = st.columns(3)
    for k, feature in enumerate(cfg["numeric"]):
        customer[feature] = cols[k % 3].number_input(READABLE.get(feature, feature), value=float(customer[feature]), key=f"{cid}-{feature}")
    p = churn_probability(bundle, customer)
    drivers = risk_drivers(bundle, customer)
    left, right = st.columns([1, 2])
    left.metric("Churn risk", f"{p:.0%}")
    left.progress(p)
    if drivers:
        right.altair_chart(alt.Chart(pd.DataFrame(drivers)).mark_bar(color="#ff4b8b").encode(
            x=alt.X("impact:Q", title="Push towards churn"), y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250)),
            tooltip=["feature", "value", "impact"]).properties(height=180, title="Top risk drivers"), width="stretch")
    if st.button("✨ Write explanation", type="primary"):
        with st.spinner("Writing explanation..."):
            st.info(f"**{name}**\n\n" + explain(customer, p, drivers, cfg["store"]))

with tab_model:
    labels = {"logistic_regression_default_0.5": "Logistic regression (0.5 cut-off)",
              "logistic_regression_tuned": "Logistic regression, tuned (used)",
              "gradient_boosting_tuned": "Gradient boosting, tuned"}
    table = pd.DataFrame({labels[k]: v for k, v in metrics.items() if k in labels}).T.reset_index(names="model")
    st.markdown("**All three models score within a few points of each other.** The app uses the tuned logistic regression "
                "(pink), because it explains each prediction with its own coefficients.")
    long = table.melt("model", ["f1", "precision", "recall", "roc_auc"], var_name="metric")
    long["metric"] = long["metric"].map({"f1": "F1", "precision": "Precision", "recall": "Recall", "roc_auc": "ROC AUC"})
    y = alt.Y("metric:N", title=None, sort=["F1", "Precision", "Recall", "ROC AUC"], axis=alt.Axis(labelFontSize=13))
    bars = alt.Chart(long).encode(
        y=y, yOffset=alt.YOffset("model:N", sort=list(labels.values())),
        x=alt.X("value:Q", scale=alt.Scale(domain=[0, 1.08], nice=False), title=None,
              axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format=".2f")),
        color=alt.Color("model:N", sort=list(labels.values()), title=None,
                        scale=alt.Scale(range=["#5b6b8c", "#ff4b8b", "#4cc9f0"]),
                        legend=alt.Legend(orient="top", direction="horizontal", labelLimit=300, labelFontSize=12)),
        tooltip=["model:N", "metric:N", alt.Tooltip("value:Q", format=".3f")])
    chart = bars.mark_bar(height=14, cornerRadiusEnd=3) + bars.mark_text(align="left", dx=4, fontSize=12).encode(
        text=alt.Text("value:Q", format=".2f"), color=alt.value("#f5f6fa"))
    st.altair_chart(chart.properties(height=380), width="stretch")
    st.dataframe(table.set_index("model"), width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in ["f1", "precision", "recall", "roc_auc", "threshold"]})
    st.caption(f"Test set: {metrics['test_rows']:,} customers, churn rate {metrics['churn_rate']:.0%}. "
               "Precision: of the flagged customers, how many really left. Recall: of those who left, how many we flagged.")
