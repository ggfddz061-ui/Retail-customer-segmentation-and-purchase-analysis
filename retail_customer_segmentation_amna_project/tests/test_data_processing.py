import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_processing import clean_transactions, build_rfm

def fixture_transactions():
    rows = []
    for cust in range(101, 111):
        for order in range(1, (cust % 4) + 2):
            invoice = f"{500000 + cust * 10 + order}"
            rows.append({
                "InvoiceNo": invoice,
                "StockCode": "ITEM01",
                "Description": "Sample item",
                "Quantity": 2,
                "InvoiceDate": pd.Timestamp("2011-10-01") + pd.Timedelta(days=order * cust % 30),
                "UnitPrice": 5.0 + (cust % 3),
                "CustomerID": str(cust),
                "Country": "United Kingdom"
            })
    return pd.DataFrame(rows)

def test_cleaning_excludes_cancelled_and_nonpositive_lines():
    df = fixture_transactions()
    extra = df.iloc[[0]].copy()
    extra["InvoiceNo"] = "C999999"
    negative = df.iloc[[1]].copy()
    negative["Quantity"] = -2
    raw = pd.concat([df, extra, negative], ignore_index=True)
    clean, report = clean_transactions(raw)
    assert clean["InvoiceNo"].str.startswith("C").sum() == 0
    assert (clean["Quantity"] > 0).all()
    assert report["raw_transaction_lines"] == len(raw)
    assert report["clean_positive_sales_lines"] == len(clean)

def test_rfm_has_one_row_per_customer_and_distinct_invoice_frequency():
    clean, _ = clean_transactions(fixture_transactions())
    rfm, reference_date = build_rfm(clean)
    assert rfm["CustomerID"].is_unique
    assert {"Recency", "Frequency", "Monetary"}.issubset(rfm.columns)
    assert (rfm["Recency"] >= 0).all()
    assert (rfm["Frequency"] >= 1).all()
    assert (rfm["Monetary"] > 0).all()
    assert reference_date > clean["InvoiceDate"].max()
