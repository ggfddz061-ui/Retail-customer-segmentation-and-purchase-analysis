"""Generate individual report figures and a single eight-panel executive dashboard."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports/figures"

def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=220, bbox_inches="tight")
    plt.close(fig)

def create_figures(cleaned, segmented, profile, metrics, quality, metadata):
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 01 — data quality and cleaning audit
    fig, ax = plt.subplots(figsize=(10, 6))
    quality_items = {
        "Raw transaction lines": quality["raw_transaction_lines"],
        "Clean positive sales lines": quality["clean_positive_sales_lines"],
        "Missing customer IDs": quality["missing_customer_id_rows"],
        "Cancellation invoice rows": quality["cancellation_invoice_rows"],
        "Non-positive quantity": quality["non_positive_quantity_rows"],
        "Non-positive unit price": quality["non_positive_unit_price_rows"]
    }
    bars = ax.bar(list(quality_items), list(quality_items.values()))
    ax.bar_label(bars, labels=[f"{v:,}" for v in quality_items.values()], padding=3, fontsize=8)
    ax.set_title("Data Quality and Transaction Cleaning Summary", loc="left", fontweight="bold")
    ax.set_ylabel("Transaction-line records")
    ax.tick_params(axis="x", rotation=22)
    _save(fig, "01_data_quality_summary.png")

    # 02 — monthly revenue
    monthly = cleaned.set_index("InvoiceDate").resample("MS")["Sales"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(monthly["InvoiceDate"], monthly["Sales"], marker="o", linewidth=2)
    ax.set_title("Monthly Retail Revenue Trend", loc="left", fontweight="bold")
    ax.set_xlabel("Invoice month")
    ax.set_ylabel("Revenue (GBP)")
    ax.tick_params(axis="x", rotation=35)
    _save(fig, "02_monthly_revenue_trend.png")

    # 03 — top countries
    countries = cleaned.groupby("Country")["Sales"].sum().nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(countries.index, countries.values)
    ax.set_title("Top 10 Countries by Sales Revenue", loc="left", fontweight="bold")
    ax.set_xlabel("Revenue (GBP)")
    _save(fig, "03_top_countries_revenue.png")

    # 04 — top products
    products = (cleaned.groupby("Description")["Sales"].sum()
                .nlargest(10).sort_values())
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(products.index.astype(str), products.values)
    ax.set_title("Top 10 Products by Sales Revenue", loc="left", fontweight="bold")
    ax.set_xlabel("Revenue (GBP)")
    _save(fig, "04_top_products_revenue.png")

    # 05 — RFM distributions
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, feature, label in zip(
        axes, ["Recency", "Frequency", "Monetary"],
        ["Recency (days)", "Frequency (invoices)", "Monetary (GBP)"]
    ):
        values = np.log1p(segmented[feature].clip(upper=segmented[feature].quantile(.99)))
        ax.hist(values, bins=35, edgecolor="white", alpha=.9)
        ax.set_title(feature, fontweight="bold")
        ax.set_xlabel(f"log(1 + {label})")
        ax.set_ylabel("Customers")
    fig.suptitle("Customer RFM Feature Distributions", fontsize=16, fontweight="bold", y=1.04)
    _save(fig, "05_rfm_distributions.png")

    # 06 — elbow method (inertia)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(metrics["k"], metrics["inertia"], marker="o", linewidth=2)
    selected_k = int(metadata["selected_k"])
    ax.axvline(selected_k, linestyle="--", label=f"Selected k = {selected_k}")
    ax.set_title("K-Means Elbow Diagnostic", loc="left", fontweight="bold")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.legend()
    _save(fig, "06_elbow_method.png")

    # 07 — silhouette trend
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(metrics["k"], metrics["silhouette_score"], marker="o", linewidth=2)
    best_score = metrics.loc[metrics["k"] == selected_k, "silhouette_score"].iloc[0]
    ax.scatter([selected_k], [best_score], s=100, marker="*",
               label=f"Selected k = {selected_k}; score = {best_score:.3f}")
    ax.set_title("Silhouette Score by Candidate Cluster Count", loc="left", fontweight="bold")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score (higher is better)")
    ax.legend()
    _save(fig, "07_silhouette_trend.png")

    # 08 — cluster size
    count_data = profile.sort_values("CustomerCount", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(count_data["Segment"], count_data["CustomerCount"])
    ax.bar_label(bars, labels=[f"{v:,}" for v in count_data["CustomerCount"]], padding=3, fontsize=8)
    ax.set_title("Customer Count by Machine Learning Segment", loc="left", fontweight="bold")
    ax.set_xlabel("Number of customers")
    _save(fig, "08_cluster_sizes.png")

    # 09 — PCA cluster map
    fig, ax = plt.subplots(figsize=(11, 8))
    for segment in sorted(segmented["Segment"].unique()):
        part = segmented[segmented["Segment"] == segment]
        ax.scatter(part["PCA1"], part["PCA2"], s=20, alpha=.58, label=segment)
    ax.set_title("Customer Segments in 2D PCA Space", loc="left", fontweight="bold")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(fontsize=8, loc="best")
    _save(fig, "09_pca_customer_segments.png")

    # 10 — cluster RFM median heatmap
    heat = profile.set_index("Segment")[["Recency", "Frequency", "Monetary"]].copy()
    heat = (heat - heat.mean()) / heat.std(ddof=0).replace(0, 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(heat, annot=True, fmt=".2f", center=0, ax=ax,
                cbar_kws={"label": "Standardized cluster median"})
    ax.set_title("RFM Profile Comparison Across Clusters", loc="left", fontweight="bold")
    ax.set_xlabel("RFM metric")
    ax.set_ylabel("Customer segment")
    _save(fig, "10_cluster_rfm_heatmap.png")

    # 11 — frequency versus monetary
    fig, ax = plt.subplots(figsize=(10, 7))
    for segment in sorted(segmented["Segment"].unique()):
        part = segmented[segmented["Segment"] == segment]
        ax.scatter(part["Frequency"], part["Monetary"], s=22, alpha=.5, label=segment)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Customer Purchase Frequency vs Monetary Value", loc="left", fontweight="bold")
    ax.set_xlabel("Distinct invoices per customer (log scale)")
    ax.set_ylabel("Total customer spending in GBP (log scale)")
    ax.legend(fontsize=8)
    _save(fig, "11_frequency_vs_monetary.png")

    # 12 — recency by cluster
    fig, ax = plt.subplots(figsize=(12, 6))
    ordered = profile.sort_values("Recency")["Segment"].tolist()
    box_data = [
        segmented.loc[segmented["Segment"] == seg, "Recency"].to_numpy()
        for seg in ordered
    ]
    ax.boxplot(box_data, tick_labels=ordered, showfliers=False)
    ax.set_title("Recency Distribution by Customer Segment", loc="left", fontweight="bold")
    ax.set_xlabel("Customer segment")
    ax.set_ylabel("Recency (days)")
    ax.tick_params(axis="x", rotation=18)
    _save(fig, "12_recency_by_segment.png")

    # Combined dashboard — eight decision-support views in one landscape canvas.
    create_dashboard(cleaned, segmented, profile, metrics, quality, metadata, monthly, countries)

def create_dashboard(cleaned, segmented, profile, metrics, quality, metadata, monthly=None, countries=None):
    monthly = monthly if monthly is not None else (
        cleaned.set_index("InvoiceDate").resample("MS")["Sales"].sum().reset_index()
    )
    countries = countries if countries is not None else (
        cleaned.groupby("Country")["Sales"].sum().nlargest(10).sort_values()
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(21, 15), constrained_layout=False)
    gs = fig.add_gridspec(4, 2, left=.065, right=.975, top=.825, bottom=.095,
                          hspace=.52, wspace=.23)
    axes = [fig.add_subplot(gs[r, c]) for r in range(4) for c in range(2)]

    fig.suptitle("RETAIL CUSTOMER SEGMENTATION | ANALYTICS OVERVIEW",
                 x=.065, y=.965, ha="left", fontsize=23, fontweight="bold")
    fig.text(.065, .932,
             "150,000 synthetic transaction lines  •  RFM feature engineering  •  K-Means unsupervised learning",
             ha="left", va="center", fontsize=11)

    kpis = [
        ("RAW TRANSACTION LINES", f"{quality['raw_transaction_lines']:,}"),
        ("CLEAN SALES LINES", f"{quality['clean_positive_sales_lines']:,}"),
        ("CUSTOMERS SEGMENTED", f"{len(segmented):,}"),
        ("SELECTED CLUSTERS", f"{metadata['selected_k']}  •  silhouette {metadata['best_silhouette_score']:.3f}")
    ]
    xs = [.065, .295, .525, .755]
    for x, (label, value) in zip(xs, kpis):
        fig.text(x, .892, label, fontsize=9, fontweight="bold", ha="left")
        fig.text(x, .865, value, fontsize=14, fontweight="bold", ha="left")

    # 01 monthly revenue
    ax = axes[0]
    ax.plot(monthly["InvoiceDate"], monthly["Sales"], marker="o", linewidth=2)
    ax.set_title("01 | Monthly sales revenue", loc="left", fontweight="bold")
    ax.set_ylabel("Revenue (GBP)")
    ax.tick_params(axis="x", rotation=25)

    # 02 countries
    ax = axes[1]
    ax.barh(countries.index, countries.values)
    ax.set_title("02 | Top countries by revenue", loc="left", fontweight="bold")
    ax.set_xlabel("Revenue (GBP)")

    # 03 distributions of RFM
    ax = axes[2]
    rfm_cols = ["Recency", "Frequency", "Monetary"]
    medians = segmented[rfm_cols].median()
    labels = ["Recency", "Frequency", "Monetary"]
    vals = [segmented[c].clip(upper=segmented[c].quantile(.99)) for c in rfm_cols]
    positions = [1, 2, 3]
    ax.boxplot([np.log1p(v) for v in vals], tick_labels=labels, showfliers=False)
    ax.set_title("03 | Customer RFM distributions", loc="left", fontweight="bold")
    ax.set_ylabel("log(1 + metric value)")

    # 04 model selection curves
    ax = axes[3]
    ax2 = ax.twinx()
    line1 = ax.plot(metrics["k"], metrics["inertia"], marker="o", label="Inertia")
    line2 = ax2.plot(metrics["k"], metrics["silhouette_score"], marker="s",
                     linestyle="--", label="Silhouette")
    ax.axvline(metadata["selected_k"], linestyle=":", linewidth=1.6)
    ax.set_title("04 | K-Means model selection trends", loc="left", fontweight="bold")
    ax.set_xlabel("Candidate cluster count (k)")
    ax.set_ylabel("Inertia")
    ax2.set_ylabel("Silhouette score")
    lines = line1 + line2
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="best")

    # 05 cluster sizes
    ax = axes[4]
    size_profile = profile.sort_values("CustomerCount")
    bars = ax.barh(size_profile["Segment"], size_profile["CustomerCount"])
    ax.bar_label(bars, labels=[f"{v:,}" for v in size_profile["CustomerCount"]], padding=2, fontsize=7)
    ax.set_title("05 | Customers by segment", loc="left", fontweight="bold")
    ax.set_xlabel("Customers")

    # 06 PCA
    ax = axes[5]
    for seg in sorted(segmented["Segment"].unique()):
        part = segmented[segmented["Segment"] == seg]
        ax.scatter(part["PCA1"], part["PCA2"], s=14, alpha=.5, label=seg)
    ax.set_title("06 | PCA map of customer segments", loc="left", fontweight="bold")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend(fontsize=6.5, loc="best")

    # 07 RFM segment profile heatmap
    ax = axes[6]
    heat = profile.set_index("Segment")[["Recency", "Frequency", "Monetary"]].copy()
    heat = (heat - heat.mean()) / heat.std(ddof=0).replace(0, 1)
    sns.heatmap(heat, annot=True, fmt=".1f", center=0, ax=ax,
                cbar_kws={"label": "Standardized median"})
    ax.set_title("07 | RFM segment profile", loc="left", fontweight="bold")
    ax.set_xlabel("RFM measure")
    ax.set_ylabel("")

    # 08 spend versus frequency
    ax = axes[7]
    for seg in sorted(segmented["Segment"].unique()):
        part = segmented[segmented["Segment"] == seg]
        ax.scatter(part["Frequency"], part["Monetary"], s=14, alpha=.5, label=seg)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("08 | Purchase frequency vs spending", loc="left", fontweight="bold")
    ax.set_xlabel("Distinct invoices (log scale)")
    ax.set_ylabel("Monetary value GBP (log scale)")

    fig.text(.065, .025,
             "DATA NOTE: Fully synthetic transaction data generated by this project. Customer segments are statistical groups, not known labels or proof of future behaviour.",
             ha="left", fontsize=8.5)
    png_path = FIG_DIR / "00_full_analytics_dashboard.png"
    pdf_path = FIG_DIR / "00_full_analytics_dashboard.pdf"
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Combined dashboard: {png_path}")
    print(f"Dashboard PDF: {pdf_path}")
