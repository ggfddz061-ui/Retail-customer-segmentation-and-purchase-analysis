"""Run the full synthetic retail customer segmentation workflow."""
from pathlib import Path
import argparse
import json

from data_generation import generate_transactions
from data_processing import (
    load_transactions, clean_transactions, build_rfm, save_processed
)
from modeling import train_kmeans
from visualization import create_figures

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data/raw/retail_transactions_150k.csv"

def main():
    parser = argparse.ArgumentParser(description="Synthetic Retail Customer Segmentation pipeline")
    parser.add_argument("--input", default=None,
                        help="Optional local .xlsx or .csv transaction file. If omitted, uses generated CSV.")
    parser.add_argument("--records", type=int, default=150_000,
                        help="Number of synthetic transaction lines to generate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regenerate-data", action="store_true",
                        help="Regenerate synthetic data even if the default CSV already exists.")
    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=8)
    args = parser.parse_args()

    if args.input is None:
        if args.regenerate_data or not RAW_FILE.exists():
            print("\n[1/6] Generating synthetic retail transaction data...")
            generate_transactions(args.records, args.seed, RAW_FILE)
        else:
            print(f"\n[1/6] Using existing generated data: {RAW_FILE}")
        input_path = RAW_FILE
    else:
        print("\n[1/6] Using supplied transaction file...")
        input_path = Path(args.input)

    print("\n[2/6] Loading transaction lines...")
    raw = load_transactions(input_path)
    print(f"Loaded {len(raw):,} transaction lines.")

    print("\n[3/6] Cleaning and validating...")
    cleaned, quality = clean_transactions(raw)
    rfm, reference_date = build_rfm(cleaned)
    quality = save_processed(cleaned, rfm, quality, reference_date)
    print(f"Eligible positive sales lines: {len(cleaned):,}")
    print(f"Customers for RFM analysis: {len(rfm):,}")

    print("\n[4/6] Training and selecting K-Means...")
    segmented, profile, metrics, model_metadata = train_kmeans(
        rfm, min_k=args.min_k, max_k=args.max_k
    )
    print(
        f"Selected k={model_metadata['selected_k']} "
        f"(silhouette={model_metadata['best_silhouette_score']:.4f})"
    )

    print("\n[5/6] Creating individual figures and combined dashboard...")
    create_figures(cleaned, segmented, profile, metrics, quality, model_metadata)

    print("\n[6/6] Writing analysis report...")
    write_report(quality, profile, metrics, model_metadata)
    print("\nPipeline completed successfully.")
    print(f"Dashboard: {ROOT / 'reports/figures/00_full_analytics_dashboard.png'}")

def write_report(quality, profile, metrics, metadata):
    lines = [
        "# Retail Customer Segmentation — Implementation Results", "",
        "> **Data notice:** This analysis uses a fully synthetic dataset generated for this project. It is not real retailer data.", "",
        "## Dataset and cleaning",
        f"- Raw synthetic transaction lines: **{quality['raw_transaction_lines']:,}**",
        f"- Clean positive sales lines: **{quality['clean_positive_sales_lines']:,}**",
        f"- Customers clustered: **{quality['rfm_customer_count']:,}**",
        f"- Simulated date range: **{quality['date_min']} to {quality['date_max']}**",
        f"- Eligible sales total: **GBP {quality['positive_sales_total_gbp']:,.2f}**",
        f"- RFM reference date: **{quality['rfm_reference_date']}**", "",
        "## Model selection",
        f"- Algorithm: **{metadata['algorithm']}**",
        f"- Selected cluster count: **{metadata['selected_k']}**",
        f"- Best silhouette score: **{metadata['best_silhouette_score']:.4f}**",
        "- Selection rule: highest silhouette score over the configured candidate k values.",
        "- Inertia and silhouette trends are exported in `outputs/k_selection_metrics.csv`.", "",
        "## Customer cluster profiles",
        "| Segment | Customers | Share | Median Recency (days) | Median Frequency (invoices) | Median Monetary (GBP) |",
        "|---|---:|---:|---:|---:|---:|"
    ]
    for _, row in profile.sort_values("CustomerCount", ascending=False).iterrows():
        lines.append(
            f"| {row['Segment']} | {int(row['CustomerCount']):,} | "
            f"{row['CustomerSharePct']:.2f}% | {row['Recency']:.1f} | "
            f"{row['Frequency']:.1f} | {row['Monetary']:,.2f} |"
        )
    lines += [
        "", "## Interpretation",
        "RFM clustering groups customers with similar purchase recency, invoice frequency and spending. "
        "Descriptive segment names are assigned from cluster-level RFM profiles. The hidden simulation profiles "
        "are not included in the modelling features, and no ground-truth class is provided to the algorithm.", "",
        "## Limitations",
        "- All records are synthetic and based on documented simulation assumptions.",
        "- The results demonstrate an educational workflow and do not prove actual market behaviour.",
        "- K-Means is sensitive to scaling, distribution shape and cluster-count choice.",
        "- Segment labels are descriptive summaries, not guaranteed predictions of future purchase behaviour.",
        "- Unsupervised clustering does not have a labelled test target, so accuracy, precision and recall are not suitable here.", "",
        "## Figures",
        "See `reports/figures/` for twelve individual figures and the combined eight-panel dashboard."
    ]
    (ROOT / "reports/CLUSTERING_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    main()
