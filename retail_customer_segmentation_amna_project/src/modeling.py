"""RFM transformation, K-Means model selection and customer cluster profiling."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
FEATURES = ["Recency", "Frequency", "Monetary"]

def _business_description(profile, overall):
    recency = profile["Recency"]
    frequency = profile["Frequency"]
    monetary = profile["Monetary"]

    if recency <= overall["Recency"] and frequency >= overall["Frequency"] and monetary >= overall["Monetary"]:
        return "Champions / High Value"
    if recency > overall["Recency"] and frequency >= overall["Frequency"]:
        return "At Risk / Previously Active"
    if recency <= overall["Recency"] and frequency < overall["Frequency"] and monetary >= overall["Monetary"]:
        return "Promising / Recent Buyers"
    if recency <= overall["Recency"] and frequency < overall["Frequency"]:
        return "New / Occasional Buyers"
    return "Low Engagement / Lapsed"

def train_kmeans(rfm, min_k=2, max_k=8, random_state=42, silhouette_sample=3000):
    if len(rfm) < min_k + 1:
        raise ValueError("At least three eligible customers are required for clustering.")

    # RFM metrics are strongly right-skewed. Log1p reduces skew before standardization.
    X_log = np.log1p(rfm[FEATURES].astype(float))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)

    upper_k = min(max_k, len(rfm) - 1)
    candidate_rows = []
    fitted_models = {}
    for k in range(min_k, upper_k + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20, max_iter=500)
        labels = model.fit_predict(X_scaled)
        score = silhouette_score(
            X_scaled, labels,
            sample_size=min(silhouette_sample, len(rfm)),
            random_state=random_state
        )
        candidate_rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette_score": float(score)
        })
        fitted_models[k] = model

    metrics = pd.DataFrame(candidate_rows)
    # Select the candidate with the strongest average silhouette separation.
    best_k = int(metrics.loc[metrics["silhouette_score"].idxmax(), "k"])
    best_model = fitted_models[best_k]
    labels = best_model.labels_

    segmented = rfm.copy()
    segmented["Cluster"] = labels

    profile = segmented.groupby("Cluster").agg(
        CustomerCount=("CustomerID", "count"),
        Recency=("Recency", "median"),
        Frequency=("Frequency", "median"),
        Monetary=("Monetary", "median"),
        MeanRecency=("Recency", "mean"),
        MeanFrequency=("Frequency", "mean"),
        MeanMonetary=("Monetary", "mean")
    ).reset_index()

    overall = rfm[FEATURES].median().to_dict()
    names = {}
    for _, row in profile.iterrows():
        description = _business_description(row, overall)
        names[int(row["Cluster"])] = f"{description} (Cluster {int(row['Cluster'])})"

    segmented["Segment"] = segmented["Cluster"].map(names)
    profile["Segment"] = profile["Cluster"].map(names)
    profile["CustomerSharePct"] = (profile["CustomerCount"] / len(segmented) * 100).round(2)

    # PCA is for a 2D visualization only; K-Means is trained in the 3D standardized RFM space.
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=random_state)
    pca_points = pca.fit_transform(X_scaled)
    segmented["PCA1"] = pca_points[:, 0]
    segmented["PCA2"] = pca_points[:, 1]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "scaler": scaler,
        "kmeans": best_model,
        "features": FEATURES,
        "transformation": "log1p then StandardScaler",
        "selected_k": best_k,
        "pca": pca
    }, MODEL_DIR / "customer_segmentation_model.joblib")

    metrics.to_csv(OUTPUT_DIR / "k_selection_metrics.csv", index=False)
    profile.to_csv(OUTPUT_DIR / "cluster_profiles.csv", index=False)
    segmented.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)

    model_metadata = {
        "algorithm": "K-Means",
        "selected_k": best_k,
        "selection_method": "Highest silhouette score over candidate k values",
        "candidate_k_values": [int(k) for k in metrics["k"]],
        "best_silhouette_score": float(metrics.loc[metrics["k"] == best_k, "silhouette_score"].iloc[0]),
        "inertia_at_selected_k": float(best_model.inertia_),
        "customers_clustered": int(len(segmented)),
        "features": FEATURES,
        "feature_transform": "log1p followed by StandardScaler",
        "random_state": random_state,
        "note": "PCA coordinates are used only for visualization; clustering is performed in standardized three-feature RFM space."
    }
    (OUTPUT_DIR / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2), encoding="utf-8"
    )
    return segmented, profile, metrics, model_metadata

def assign_new_customer_segments(customer_rfm, model_path=None):
    """Example reusable inference function for new customer-level RFM rows."""
    path = Path(model_path) if model_path else MODEL_DIR / "customer_segmentation_model.joblib"
    bundle = joblib.load(path)
    X = np.log1p(customer_rfm[ bundle["features"] ].astype(float))
    scaled = bundle["scaler"].transform(X)
    return bundle["kmeans"].predict(scaled)
