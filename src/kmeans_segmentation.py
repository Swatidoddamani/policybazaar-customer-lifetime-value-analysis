
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RFM_FILE = REPORT_DIR / "rfm_analysis.csv"

# ==========================================
# 2. LOAD RFM DATA
# ==========================================

print("\n========== K-MEANS SEGMENTATION ==========")

rfm = pd.read_csv(RFM_FILE)

print("RFM dataset loaded:", rfm.shape)

# ==========================================
# 3. SELECT FEATURES
# ==========================================

features = ["Recency", "Frequency", "Monetary"]

X = rfm[features].copy()

# Ensure numeric values
X = X.apply(pd.to_numeric, errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

# ==========================================
# 4. TRANSFORM SKEWED DATA
# ==========================================

# Log transformation reduces the effect
# of very large monetary values.

X_log = np.log1p(X)

# ==========================================
# 5. SCALE FEATURES
# ==========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_log)

print("Feature scaling completed.")

# ==========================================
# 6. APPLY K-MEANS CLUSTERING
# ==========================================

NUMBER_OF_CLUSTERS = 5

kmeans = KMeans(
    n_clusters=NUMBER_OF_CLUSTERS,
    random_state=42,
    n_init=20,
    max_iter=300
)

rfm["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nK-Means clustering completed.")
print("Number of clusters:", NUMBER_OF_CLUSTERS)

# ==========================================
# 7. CALCULATE SILHOUETTE SCORE
# ==========================================

# Use a reproducible sample to reduce
# computation time for 50,000 records.

sample_size = min(5000, len(rfm))

silhouette = silhouette_score(
    X_scaled,
    rfm["Cluster"],
    sample_size=sample_size,
    random_state=42
)

print("\nSilhouette Score:", round(silhouette, 4))
print("Silhouette Percentage:", round(silhouette * 100, 2), "%")

# ==========================================
# 8. CREATE CLUSTER PROFILES
# ==========================================

cluster_profiles = rfm.groupby("Cluster").agg(
    Customer_Count=("customer_id", "count"),
    Average_Recency=("Recency", "mean"),
    Average_Frequency=("Frequency", "mean"),
    Average_Monetary=("Monetary", "mean"),
    Median_Monetary=("Monetary", "median")
).reset_index()

cluster_profiles["Customer_Percentage"] = (
    cluster_profiles["Customer_Count"]
    / len(rfm) * 100
)

# ==========================================
# 9. ASSIGN DESCRIPTIVE SEGMENT NAMES
# ==========================================

# Names are assigned after comparing the
# average RFM behaviour of each cluster.


# ==========================================
# 9. ASSIGN FIVE DISTINCT SEGMENT NAMES
# ==========================================

cluster_profiles["Segment_Name"] = "Potential Customers"

# Identify customers with no successful purchases
no_purchase = cluster_profiles[
    cluster_profiles["Average_Frequency"] == 0
].index

cluster_profiles.loc[
    no_purchase, "Segment_Name"
] = "No Successful Purchase"

# Work with clusters that have successful purchases
active_profiles = cluster_profiles.drop(no_purchase)

# Most recently active cluster
recent_cluster = active_profiles[
    "Average_Recency"
].idxmin()

cluster_profiles.loc[
    recent_cluster, "Segment_Name"
] = "Recent Active Customers"

# Least recently active cluster
remaining = active_profiles.drop(recent_cluster)

risk_cluster = remaining[
    "Average_Recency"
].idxmax()

cluster_profiles.loc[
    risk_cluster, "Segment_Name"
] = "At Risk Customers"

# Highest monetary value among remaining clusters
remaining = remaining.drop(risk_cluster)

high_value_cluster = remaining[
    "Average_Monetary"
].idxmax()

cluster_profiles.loc[
    high_value_cluster, "Segment_Name"
] = "High Value Customers"

# Assign the remaining cluster as potential customers
rfm = rfm.merge(
    cluster_profiles[["Cluster", "Segment_Name"]],
    on="Cluster",
    how="left"
)


# ==========================================
# 10. SAVE OUTPUT FILES
# ==========================================

SEGMENT_FILE = REPORT_DIR / "customer_segments.csv"
PROFILE_FILE = REPORT_DIR / "cluster_profiles.csv"

rfm.to_csv(SEGMENT_FILE, index=False)
cluster_profiles.to_csv(PROFILE_FILE, index=False)

# ==========================================
# 11. SAVE TRAINED MODEL AND SCALER
# ==========================================

joblib.dump(
    {
        "model": kmeans,
        "scaler": scaler,
        "features": features
    },
    MODEL_DIR / "kmeans_model.joblib"
)

# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\n========== CLUSTER DISTRIBUTION ==========")

print(
    rfm["Cluster"].value_counts().sort_index()
)

print("\n========== CLUSTER PROFILES ==========")

print(
    cluster_profiles.round(2).to_string(index=False)
)

print("\n========== SEGMENT DISTRIBUTION ==========")

print(
    rfm["Segment_Name"].value_counts()
)

print("\n========== SAVED FILES ==========")

print("Customer segments:", SEGMENT_FILE)
print("Cluster profiles:", PROFILE_FILE)
print("K-Means model:", MODEL_DIR / "kmeans_model.joblib")

print("\nK-Means segmentation completed successfully!")
