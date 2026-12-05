"""Builds REAL churn data from real transactions: data/uci_customers.csv

Source: "Online Retail II", UCI Machine Learning Repository (CC BY 4.0).
https://archive.ics.uci.edu/dataset/502/online+retail+ii
About 1 million real transactions from a UK online gift retailer, Dec 2009 to Dec 2011.

The dataset has no "churned" column, so we create one the standard way:
pick a CUTOFF date, describe each customer using only what happened BEFORE it,
and call them churned if they bought nothing in the 90 days AFTER it.

Run: python data/fetch_uci_customers.py
     (or pass the path of an online_retail_II.xlsx you already downloaded)
"""
import io
import sys
import urllib.request
import zipfile
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
OUT = "data/uci_customers.csv"
HORIZON_DAYS = 90


def build_customers(tx, cutoff):
    tx = tx.dropna(subset=["Customer ID"]).copy()   # guest checkouts can't be tracked, so they can't churn
    tx["customer_id"] = tx["Customer ID"].astype(int).astype(str)
    tx["is_cancel"] = tx["Invoice"].astype(str).str.startswith("C")
    tx["amount"] = tx["Quantity"] * tx["Price"]

    before = tx[tx["InvoiceDate"] < cutoff]
    after = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < cutoff + pd.Timedelta(days=HORIZON_DAYS))]
    orders = before[~before["is_cancel"] & (before["Quantity"] > 0) & (before["Price"] > 0)]
    six_months_ago = cutoff - pd.Timedelta(days=180)

    g = orders.groupby("customer_id")
    df = pd.DataFrame({
        "tenure_months": (cutoff - g["InvoiceDate"].min()).dt.days / 30,
        "days_since_last_order": (cutoff - g["InvoiceDate"].max()).dt.days,
        "orders_last_6m": orders[orders["InvoiceDate"] >= six_months_ago].groupby("customer_id")["Invoice"].nunique(),
        "avg_order_value_gbp": g["amount"].sum() / g["Invoice"].nunique(),
        "distinct_products": g["StockCode"].nunique(),
        "returns_last_6m": before[before["is_cancel"] & (before["InvoiceDate"] >= six_months_ago)].groupby("customer_id")["Invoice"].nunique(),
        "country": g["Country"].agg(lambda c: c.mode()[0]),
    }).fillna({"orders_last_6m": 0, "returns_last_6m": 0})
    df["tenure_months"] = df["tenure_months"].round(1)
    df["avg_order_value_gbp"] = df["avg_order_value_gbp"].round(2)
    # Small countries -> "Other", so the model doesn't learn from 3 customers in one country.
    top = df["country"].value_counts().index[:5]
    df["country"] = df["country"].where(df["country"].isin(top), "Other")

    bought_after = set(after.loc[~after["is_cancel"] & (after["Quantity"] > 0), "customer_id"])
    df["churned"] = (~df.index.isin(bought_after)).astype(int)
    return df.rename_axis("customer_id").reset_index()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        xlsx = sys.argv[1]
    else:
        print("Downloading about 45 MB from UCI...")
        zipped = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read()))
        xlsx = io.BytesIO(zipped.read(next(n for n in zipped.namelist() if n.endswith(".xlsx"))))
    print("Reading the Excel file (takes a minute or two)...")
    tx = pd.concat(pd.read_excel(xlsx, sheet_name=None).values(), ignore_index=True)
    # The data ends on 2011-12-09, so the last full 90-day window starts on 2011-09-10.
    cutoff = tx["InvoiceDate"].max().normalize() - pd.Timedelta(days=HORIZON_DAYS)
    df = build_customers(tx, cutoff)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT}: {len(df)} customers, cutoff {cutoff.date()}, churn rate {df['churned'].mean():.1%}")
