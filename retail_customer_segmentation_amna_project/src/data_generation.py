"""Generate reproducible synthetic retail transaction-line data."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw"
DEFAULT_OUTPUT = RAW_DIR / "retail_transactions_150k.csv"

SEGMENTS = ["frequent_high_spend", "regular", "recent_light", "at_risk", "lapsed"]
SEGMENT_PROB = np.array([0.12, 0.25, 0.22, 0.20, 0.21])
INVOICE_RATE_WEIGHT = np.array([5.0, 3.4, 2.2, 1.25, 0.65])
SPEND_MULTIPLIER = np.array([3.2, 1.8, 1.1, 0.9, 0.65])
COUNTRIES = [
    "United Kingdom", "Germany", "France", "EIRE", "Spain", "Netherlands",
    "Belgium", "Switzerland", "Portugal", "Australia", "Norway", "Italy"
]
COUNTRY_PROB = [0.77, .055, .045, .035, .025, .018, .012, .010, .008, .008, .007, .007]

def _exact_invoice_line_counts(rng, invoice_count, total_lines):
    """Assign realistic 1–5 line invoice sizes whose sum is exactly total_lines."""
    counts = rng.choice([1, 2, 3, 4, 5], size=invoice_count,
                        p=[.10, .20, .40, .20, .10])
    delta = int(total_lines - counts.sum())
    while delta > 0:
        candidates = np.flatnonzero(counts < 5)
        if not len(candidates):
            raise ValueError("Cannot fit requested transaction line count into invoice limits.")
        chosen = rng.choice(candidates, size=min(delta, len(candidates)), replace=False)
        counts[chosen] += 1
        delta -= len(chosen)
    while delta < 0:
        candidates = np.flatnonzero(counts > 1)
        if not len(candidates):
            raise ValueError("Cannot reduce invoice line counts to requested total.")
        chosen = rng.choice(candidates, size=min(-delta, len(candidates)), replace=False)
        counts[chosen] -= 1
        delta += len(chosen)
    assert int(counts.sum()) == int(total_lines)
    return counts

def generate_transactions(records=150_000, seed=42, output=None):
    if records < 20_000:
        raise ValueError("Use at least 20,000 rows for a meaningful segmentation demonstration.")
    rng = np.random.default_rng(seed)
    output = Path(output) if output else DEFAULT_OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)

    customer_count = max(2500, min(9000, records // 24))
    invoice_count = max(customer_count + 1, int(records / 3))
    if invoice_count > records:
        invoice_count = records

    # Hidden customer behaviour types create heterogeneous purchase histories.
    latent_segment = rng.choice(len(SEGMENTS), size=customer_count, p=SEGMENT_PROB)
    customer_rate = INVOICE_RATE_WEIGHT[latent_segment]
    customer_probability = customer_rate / customer_rate.sum()

    customer_ids = np.arange(100001, 100001 + customer_count).astype(str)
    customer_countries = rng.choice(COUNTRIES, size=customer_count, p=COUNTRY_PROB)
    customer_spend = SPEND_MULTIPLIER[latent_segment] * rng.lognormal(0, .28, customer_count)

    # Create at least one invoice for each simulated customer, then distribute
    # remaining invoices according to purchase-activity weights.
    additional_count = invoice_count - customer_count
    additional_customers = rng.choice(
        customer_count, size=additional_count, replace=True, p=customer_probability
    )
    invoice_customer = np.concatenate([np.arange(customer_count), additional_customers])
    rng.shuffle(invoice_customer)

    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2025-12-31")
    total_days = (end - start).days

    # Last-purchase offsets create realistic recency differences.
    last_offset = np.empty(customer_count, dtype=int)
    last_offset[latent_segment == 0] = rng.integers(0, 35, size=(latent_segment == 0).sum())
    last_offset[latent_segment == 1] = rng.integers(0, 75, size=(latent_segment == 1).sum())
    last_offset[latent_segment == 2] = rng.integers(0, 55, size=(latent_segment == 2).sum())
    last_offset[latent_segment == 3] = rng.integers(75, 230, size=(latent_segment == 3).sum())
    last_offset[latent_segment == 4] = rng.integers(220, total_days + 1, size=(latent_segment == 4).sum())

    # First invoice per customer is the last-purchase anchor. Other invoices
    # occur earlier, so recency differs by the hidden activity profile.
    anchor_positions = np.full(customer_count, -1, dtype=int)
    for pos, cust in enumerate(invoice_customer):
        if anchor_positions[cust] == -1:
            anchor_positions[cust] = pos
    last_purchase_day = total_days - last_offset
    # Vectorized dates for all non-anchor invoices: never later than each customer's anchor.
    customer_latest_day_for_invoice = last_purchase_day[invoice_customer]
    date_offsets = np.floor(
        rng.random(invoice_count) * (customer_latest_day_for_invoice + 1)
    ).astype(int)
    date_offsets[anchor_positions] = last_purchase_day

    invoice_dates = start + pd.to_timedelta(date_offsets, unit="D")
    invoice_times = pd.to_timedelta(rng.integers(8 * 60, 21 * 60 + 1, size=invoice_count), unit="m")
    invoice_dates = invoice_dates + invoice_times

    line_counts = _exact_invoice_line_counts(rng, invoice_count, records)
    invoice_index = np.repeat(np.arange(invoice_count), line_counts)
    line_customer_idx = invoice_customer[invoice_index]
    line_latent = latent_segment[line_customer_idx]

    product_count = 650
    product_codes = np.array([f"SKU{i:05d}" for i in range(1, product_count + 1)])
    product_names = np.array([
        f"Retail Product Category {1 + ((i - 1) // 65):02d} Item {i:04d}"
        for i in range(1, product_count + 1)
    ])
    product_idx = rng.integers(0, product_count, size=records)
    base_prices = rng.lognormal(mean=2.0, sigma=.72, size=product_count)
    base_prices = np.clip(base_prices, .75, 250)
    unit_price = base_prices[product_idx] * customer_spend[line_customer_idx]
    unit_price *= rng.lognormal(0, .25, records)
    unit_price = np.clip(unit_price, .5, 450).round(2)

    quantity = np.clip(rng.geometric(.37, size=records), 1, 24).astype(int)
    # Occasional bulk purchases.
    bulk = rng.random(records) < .035
    quantity[bulk] = rng.integers(10, 65, size=bulk.sum())

    invoice_numbers = np.array([f"{5000000 + i:07d}" for i in range(invoice_count)], dtype=object)
    cancelled = rng.random(invoice_count) < .018
    invoice_numbers[cancelled] = np.array([f"C{x}" for x in invoice_numbers[cancelled]])
    line_invoice = invoice_numbers[invoice_index]

    # Introduce realistic data-quality issues for the cleaning stage.
    negative_or_zero = rng.random(records) < .006
    if negative_or_zero.any():
        rows = np.flatnonzero(negative_or_zero)
        negative_mask = rng.random(len(rows)) < .65
        quantity[rows[negative_mask]] *= -1
        quantity[rows[~negative_mask]] = 0

    zero_price = rng.random(records) < .003
    unit_price[zero_price] = 0

    line_customer_ids = customer_ids[line_customer_idx].astype(object)
    missing_customer = rng.random(records) < .025
    line_customer_ids[missing_customer] = None

    descriptions = product_names[product_idx].astype(object)
    missing_description = rng.random(records) < .0015
    descriptions[missing_description] = None

    country = customer_countries[line_customer_idx]
    invoice_str = pd.to_datetime(invoice_dates[invoice_index]).strftime("%Y-%m-%d %H:%M:%S")
    df = pd.DataFrame({
        "InvoiceNo": line_invoice,
        "StockCode": product_codes[product_idx],
        "Description": descriptions,
        "Quantity": quantity,
        "InvoiceDate": invoice_str,
        "UnitPrice": unit_price,
        "CustomerID": line_customer_ids,
        "Country": country
    })

    # Replace a small fraction of rows with exact copies to test duplicate handling
    duplicate_count = max(1, int(records * .002))
    duplicate_targets = rng.choice(records, size=duplicate_count, replace=False)
    duplicate_sources = rng.choice(records, size=duplicate_count, replace=True)
    df.iloc[duplicate_targets] = df.iloc[duplicate_sources].to_numpy()

    df.to_csv(output, index=False)

    metadata = {
        "dataset_name": "Synthetic Online Retail Transactions",
        "records": int(len(df)),
        "random_seed": int(seed),
        "date_start": str(pd.to_datetime(df["InvoiceDate"]).min()),
        "date_end": str(pd.to_datetime(df["InvoiceDate"]).max()),
        "customers_created": int(customer_count),
        "invoices_created": int(invoice_count),
        "products_created": int(product_count),
        "latent_customer_behaviour_profiles": {
            "frequent_high_spend": "Recent, frequent purchasing with higher basket values",
            "regular": "Fairly frequent purchases and medium-to-high basket values",
            "recent_light": "Recent but relatively low-frequency purchases",
            "at_risk": "Older last purchase with moderate past activity",
            "lapsed": "Longer time since last purchase and lower purchase frequency"
        },
        "data_origin": "Fully synthetic; no real retailer or customer records",
        "schema_note": "Invoice-line schema inspired by common online-retail transaction exports; not copied from UCI data",
        "quality_injections": {
            "cancellation_invoice_rate_target": 0.018,
            "missing_customer_id_rate_target": 0.025,
            "nonpositive_quantity_rate_target": 0.006,
            "zero_price_rate_target": 0.003,
            "duplicate_row_rate_target": 0.002
        },
        "currency": "GBP (simulated)",
        "important": "Latent customer profiles are used only to simulate varied purchase histories and are not included as model features or target labels."
    }
    (output.parent / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Generated {len(df):,} synthetic transaction-line records: {output}")
    return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic retail transaction data")
    parser.add_argument("--records", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    generate_transactions(args.records, args.seed, args.output)
