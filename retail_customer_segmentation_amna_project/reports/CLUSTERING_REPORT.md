# Retail Customer Segmentation — Implementation Results

> **Data notice:** This analysis uses a fully synthetic dataset generated for this project. It is not real retailer data.

## Dataset and cleaning
- Raw synthetic transaction lines: **150,000**
- Clean positive sales lines: **141,955**
- Customers clustered: **6,250**
- Simulated date range: **2024-01-01 08:03:00 to 2025-12-31 20:52:00**
- Eligible sales total: **GBP 10,491,567.54**
- RFM reference date: **2026-01-01**

## Model selection
- Algorithm: **K-Means**
- Selected cluster count: **2**
- Best silhouette score: **0.5172**
- Selection rule: highest silhouette score over the configured candidate k values.
- Inertia and silhouette trends are exported in `outputs/k_selection_metrics.csv`.

## Customer cluster profiles
| Segment | Customers | Share | Median Recency (days) | Median Frequency (invoices) | Median Monetary (GBP) |
|---|---:|---:|---:|---:|---:|
| Champions / High Value (Cluster 0) | 3,695 | 59.12% | 30.0 | 10.0 | 1,762.12 |
| Low Engagement / Lapsed (Cluster 1) | 2,555 | 40.88% | 235.0 | 3.0 | 223.02 |

## Interpretation
RFM clustering groups customers with similar purchase recency, invoice frequency and spending. Descriptive segment names are assigned from cluster-level RFM profiles. The hidden simulation profiles are not included in the modelling features, and no ground-truth class is provided to the algorithm.

## Limitations
- All records are synthetic and based on documented simulation assumptions.
- The results demonstrate an educational workflow and do not prove actual market behaviour.
- K-Means is sensitive to scaling, distribution shape and cluster-count choice.
- Segment labels are descriptive summaries, not guaranteed predictions of future purchase behaviour.
- Unsupervised clustering does not have a labelled test target, so accuracy, precision and recall are not suitable here.

## Figures
See `reports/figures/` for twelve individual figures and the combined eight-panel dashboard.