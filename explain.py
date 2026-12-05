"""Turns a churn score into a plain-English explanation and a retention idea.

Step 1 (maths, always): find which features push THIS customer's risk up the most.
   For logistic regression, each feature adds  coefficient x (scaled value)  to the score,
   so we can read the drivers straight from the model, no black box.
Step 2 (LLM, optional): Gemini turns those drivers into a short message for a marketing team.
   With no GEMINI_API_KEY, a simple template is used instead, so the app still works.
"""
import os
import pandas as pd

READABLE = {
    "days_since_last_order": "days since last order", "orders_last_6m": "orders in last 6 months",
    "late_deliveries_last_6m": "late deliveries", "support_tickets_last_6m": "support tickets",
    "returns_last_6m": "returns", "tenure_months": "months as a customer", "app_user": "uses the mobile app",
    "used_voucher_pct": "share of orders using a voucher", "avg_order_value_rm": "average order value (RM)",
    "avg_order_value_gbp": "average order value (GBP)", "distinct_products": "different products bought",
}


def risk_drivers(bundle, customer, top=3):
    """Return the features that push this customer's churn risk UP the most, biggest first."""
    pipe = bundle["model"]
    row = pipe.named_steps["prep"].transform(pd.DataFrame([customer]))
    row = row.toarray()[0] if hasattr(row, "toarray") else row[0]
    names = pipe.named_steps["prep"].get_feature_names_out()
    contrib = row * pipe.named_steps["clf"].coef_[0]
    drivers = []
    for name, c in sorted(zip(names, contrib), key=lambda x: -x[1]):
        feature = name.split("__", 1)[1]
        if c <= 0 or feature not in READABLE:  # skip things that lower risk, and city/country dummies
            continue
        drivers.append({"feature": READABLE[feature], "value": customer[feature], "impact": round(float(c), 2)})
    return drivers[:top]


def churn_probability(bundle, customer):
    return float(bundle["model"].predict_proba(pd.DataFrame([customer]))[0, 1])


def explain(customer, probability, drivers, store="a Malaysian online store"):
    facts = "; ".join(f"{d['feature']} = {d['value']}" for d in drivers) or "no strong warning signs"
    template = (f"Churn risk {probability:.0%}. Main warning signs: {facts}. "
                "Suggested action: reach out with a personalised offer and fix any service issues.")
    if not os.getenv("GEMINI_API_KEY"):
        return template
    from google import genai
    prompt = (f"A customer of {store} has a {probability:.0%} predicted chance of not buying again "
              f"in the next 90 days. The model's main reasons: {facts}. Their full profile: {customer}.\n"
              "In 3 short sentences for a marketing team: explain why they may leave, in plain English, "
              "then suggest ONE specific retention action. Only use the facts given; don't invent any.")
    try:
        client = genai.Client()  # keep a reference: a temporary client can be closed before the request finishes
        return client.models.generate_content(model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"), contents=prompt).text
    except Exception as e:  # never crash the dashboard because the AI call failed
        return template + f"\n\n_(AI explanation unavailable, showing the template instead: {type(e).__name__}: {e})_"
