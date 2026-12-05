# 🛒 Customer Churn Predictor + AI Explanations

Predicts which online-store customers are likely to **stop buying in the next 90 days**, shows **why** for each customer, and uses an LLM (Gemini) to turn that into a **plain-English note and retention action** for a marketing team.

The design point: **the prediction and the reasons come from the ML model; the LLM only rewrites them in plain language.** The LLM is told to use only the facts it's given, so it can't invent reasons.

## Results (held-out test set, 1,000 customers, 22% churn)

| Model | F1 | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| Logistic regression (threshold 0.5) | 0.50 | 0.40 | 0.66 | 0.76 |
| **Logistic regression (tuned threshold, used in app)** | **0.50** | **0.44** | **0.57** | **0.76** |
| Gradient boosting (tuned threshold) | 0.49 | 0.40 | 0.62 | 0.74 |

Full numbers are in `metrics.json`. The simpler logistic regression matched the tree model, so I kept it. It's easier to explain, and its coefficients give per-customer reasons directly. Tuning the threshold traded some recall for precision. Pick the threshold based on what a missed churner costs compared with an unneeded voucher.

## How it works

1. `data/make_customers.py` builds 5,000 **synthetic** customers (orders, recency, late deliveries, support tickets, voucher use and more). Churn is driven by realistic causes plus random noise, so the model can't be perfect.
2. `train.py` splits the data 60/20/20 (train / validation / test), scales the numbers, one-hot encodes city, and trains a class-balanced logistic regression. It picks the decision threshold on the validation set, compares against gradient boosting, and scores both once on the test set.
3. `explain.py`: for each customer, *coefficient × scaled feature value* shows how much each feature pushes their risk up. The top 3 go to Gemini, which writes a 3-sentence note. With no API key, a template is used, so everything still runs.
4. `app.py`: a Streamlit dashboard showing model scores, the 50 riskiest customers, and an explanation for any customer you pick.

## Run it

```bash
pip install -r requirements.txt
python train.py               # trains the model and writes metrics.json + model.joblib
streamlit run app.py
python test_churn.py          # quick checks
```
Optional: `export GEMINI_API_KEY=...` (free at https://aistudio.google.com/apikey) for LLM-written explanations.

## Limitations

- The data is synthetic, so the scores show the method, not real-world performance. To use real data, swap in any customer table with the same columns. One option is building features from BigQuery's public `thelook_ecommerce` dataset.
- Logistic regression assumes each feature's effect adds up independently. Interactions, such as late deliveries mattering more to new customers, would need a tree model and SHAP to explain it.
- No time-based validation. With real data, train on older months and test on newer ones.
