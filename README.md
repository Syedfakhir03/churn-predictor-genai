# 🛒 Customer Churn Predictor + AI Explanations

Predicts which online-store customers are likely to **stop buying in the next 90 days**, shows **why** for each customer, and uses an LLM (Gemini) to turn that into a **plain-English note and retention action** for a marketing team.

It runs on two datasets:

- **Synthetic Malaysian store** (`data/make_customers.py`): 5,000 made-up customers with rich features, such as late deliveries, support tickets and voucher use.
- **Real UK retailer:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from the UCI Machine Learning Repository (CC BY 4.0). It has about 1 million real transactions, 2009–2011. `data/fetch_uci_customers.py` turns those transactions into one row per customer, with a churn label.

The design point: **the prediction and the reasons come from the ML model; the LLM only rewrites them in plain language.** The LLM is told to use only the facts it's given, so it can't invent reasons.

## Results on synthetic data (held-out test set, 1,000 customers, 22% churn)

| Model | F1 | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| Logistic regression (threshold 0.5) | 0.50 | 0.40 | 0.66 | 0.76 |
| **Logistic regression (tuned threshold, used in app)** | **0.50** | **0.44** | **0.57** | **0.76** |
| Gradient boosting (tuned threshold) | 0.49 | 0.40 | 0.62 | 0.74 |

Full numbers are in `metrics.json`. The simpler logistic regression matched the tree model, so I kept it. It's easier to explain, and its coefficients give per-customer reasons directly. Tuning the threshold traded some recall for precision. Pick the threshold based on what a missed churner costs compared with an unneeded voucher.

## Real data: how churn is defined

The UCI data has no "churned" column, so `data/fetch_uci_customers.py` builds one the standard way:

1. **Cutoff date** = 90 days before the last transaction (2011-12-09), so the cutoff is 2011-09-10.
2. **Features use only data before the cutoff:** months since first purchase, days since last order, orders in the last 6 months, average order value (GBP), number of different products bought, cancelled orders in the last 6 months, and country (top 5, others grouped as "Other").
3. **Label:** `churned = 1` if the customer made no purchase in the 90 days after the cutoff.
4. Guest transactions without a Customer ID are dropped, because they can't be followed over time.

Because the features come strictly from before the cutoff and the label from after it, the model never sees the future. That's the main leakage trap in churn modelling. Your scores appear in `metrics_real.json` after you run it.

## How it works

1. `data/make_customers.py` builds 5,000 **synthetic** customers (orders, recency, late deliveries, support tickets, voucher use and more). Churn is driven by realistic causes plus random noise, so the model can't be perfect.
2. `train.py` splits the data 60/20/20 (train / validation / test), scales the numbers, one-hot encodes city, and trains a class-balanced logistic regression. It picks the decision threshold on the validation set, compares against gradient boosting, and scores both once on the test set.
3. `explain.py`: for each customer, *coefficient × scaled feature value* shows how much each feature pushes their risk up. The top 3 go to Gemini, which writes a 3-sentence note. With no API key, a template is used, so everything still runs.
4. `app.py`: a Streamlit dashboard showing model scores, the 50 riskiest customers, and an explanation for any customer you pick.

## Run it

```bash
pip install -r requirements.txt
python train.py                         # synthetic: writes metrics.json + model.joblib
python data/fetch_uci_customers.py      # one-time: downloads real UCI data (~45 MB) -> data/uci_customers.csv
python train.py --real                  # real: writes metrics_real.json + model_real.joblib
streamlit run app.py                    # pick either dataset in the app
python test_churn.py                    # quick checks
```
Optional: `export GEMINI_API_KEY=...` (free at https://aistudio.google.com/apikey) for LLM-written explanations.

## Limitations

- The synthetic data has features the real data lacks (late deliveries, support tickets), so the two models aren't directly comparable. Real data gives honest but usually lower scores.
- The real-data label uses a single cutoff. A stronger setup trains on several past cutoffs and tests on the latest one.
- Logistic regression assumes each feature's effect adds up independently. Interactions, such as late deliveries mattering more to new customers, would need a tree model and SHAP to explain it.
- No time-based validation. With real data, train on older months and test on newer ones.
