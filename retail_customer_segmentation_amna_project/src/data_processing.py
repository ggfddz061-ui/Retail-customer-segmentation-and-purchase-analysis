"""Load, validate, clean transactions and build customer-level RFM features."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data/raw/retail_transactions_150k.csv"
PROCESSED_DIR = ROOT / "data/processed"
OUTPUT_DIR = ROOT / "outputs"

REQUIRED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country"
]

def load_transactions(input_file=None):
    path = Path(input_file) if input_file else RAW_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/data_generation.py --records 150000` first."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(
            path,
            dtype={"InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"},
            engine="openpyxl"
        )
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(
            path,
            dtype={"InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"},
            encoding="utf-8"
        )
    else:
        raise ValueError("Input file must be .xlsx, .xls, or .csv")

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    return df[REQUIRED_COLUMNS].copy()

def clean_transactions(raw):
    """Keep completed, identifiable sales rows for customer segmentation."""
    df = raw.copy()
    raw_rows = int(len(df))

    for col in ["InvoiceNo", "StockCode", "CustomerID", "Country"]:
        df[col] = df[col].astype("string").str.strip()
    df["Description"] = df["Description"].astype("string").str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

    report = {
        "raw_transaction_lines": raw_rows,
        "missing_customer_id_rows": int(df["CustomerID"].isna().sum()),
        "cancellation_invoice_rows": int(df["InvoiceNo"].str.upper().str.startswith("C", na=False).sum()),
        "non_positive_quantity_rows": int((df["Quantity"] <= 0).sum()),
        "non_positive_unit_price_rows": int((df["UnitPrice"] <= 0).sum()),
        "invalid_invoice_date_rows": int(df["InvoiceDate"].isna().sum()),
        "duplicate_rows_removed": int(df.duplicated().sum()),
    }

    # Descriptions can be absent while the transaction can still be valid.
    df["Description"] = df["Description"].fillna("Unknown product")
    df = df.drop_duplicates()
    df = df.dropna(subset=["InvoiceNo", "StockCode", "InvoiceDate", "CustomerID", "Country",
                           "Quantity", "UnitPrice"])
    df = df[
        (~df["InvoiceNo"].str.upper().str.startswith("C", na=False)) &
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0)
    ].copy()

    df["CustomerID"] = df["CustomerID"].str.replace(r"\.0$", "", regex=True)
    df["Sales"] = df["Quantity"] * df["UnitPrice"]
    df = df[np.isfinite(df["Sales"]) & (df["Sales"] > 0)].copy()
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["InvoiceWeekday"] = df["InvoiceDate"].dt.day_name()

    report["clean_positive_sales_lines"] = int(len(df))
    report["unique_customers"] = int(df["CustomerID"].nunique())
    report["unique_invoices"] = int(df["InvoiceNo"].nunique())
    report["unique_products"] = int(df["StockCode"].nunique())
    report["date_min"] = str(df["InvoiceDate"].min())
    report["date_max"] = str(df["InvoiceDate"].max())
    report["positive_sales_total_gbp"] = round(float(df["Sales"].sum()), 2)
    return df, report

def build_rfm(cleaned):
    """Create one customer record. Frequency counts distinct invoices, not line items."""
    if cleaned.empty:
        raise ValueError("No eligible transactions remain after cleaning.")
    reference_date = cleaned["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    rfm = cleaned.groupby("CustomerID").agg(
        LastPurchaseDate=("InvoiceDate", "max"),
        FirstPurchaseDate=("InvoiceDate", "min"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Sales", "sum"),
        TotalQuantity=("Quantity", "sum"),
        Country=("Country", lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown")
    ).reset_index()

    rfm["Recency"] = (reference_date - rfm["LastPurchaseDate"].dt.normalize()).dt.days
    rfm["CustomerTenureDays"] = (
        rfm["LastPurchaseDate"].dt.normalize() -
        rfm["FirstPurchaseDate"].dt.normalize()
    ).dt.days
    rfm["AverageOrderValue"] = rfm["Monetary"] / rfm["Frequency"].clip(lower=1)
    rfm = rfm.replace([np.inf, -np.inf], np.nan).dropna(subset=["Recency", "Frequency", "Monetary"])
    rfm = rfm[(rfm["Recency"] >= 0) & (rfm["Frequency"] > 0) & (rfm["Monetary"] > 0)].copy()
    rfm["Frequency"] = rfm["Frequency"].astype(int)
    rfm["Recency"] = rfm["Recency"].astype(int)
    rfm["Monetary"] = rfm["Monetary"].round(2)
    return rfm, reference_date

def save_processed(cleaned, rfm, quality_report, reference_date):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_DIR / "cleaned_transactions.csv", index=False)
    rfm.to_csv(PROCESSED_DIR / "customer_rfm.csv", index=False)
    metadata = {
        **quality_report,
        "rfm_customer_count": int(len(rfm)),
        "rfm_reference_date": str(reference_date.date()),
        "currency": "GBP",
        "rfm_definition": {
            "Recency": "Days since the customer's most recent eligible purchase",
            "Frequency": "Number of distinct completed invoices",
            "Monetary": "Sum of positive sales line values (Quantity × UnitPrice)"
        }
    }
    (OUTPUT_DIR / "data_quality_report.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
