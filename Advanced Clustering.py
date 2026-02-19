# =====================================================
# ADVANCED CLUSTERING: HIERARCHICAL & DBSCAN
# =====================================================

# -------------------------------
# 1. IMPORT LIBRARIES
# -------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage


# -------------------------------
# 2. LOAD DATA FROM CSV
# -------------------------------
file_path = "customer_churn.csv"   
df = pd.read_csv(file_path)

print("Dataset Shape:", df.shape)
print(df.head())


# -------------------------------
# 3. SELECT NUMERICAL FEATURES
# -------------------------------
X = df.select_dtypes(include=["int64", "float64"])

if X.shape[1] < 2:
    raise ValueError("Need at least 2 numeric features for clustering.")

X = X.fillna(X.mean())


# -------------------------------
# 4. FEATURE SCALING
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# =====================================================
# 5. HIERARCHICAL CLUSTERING
# =====================================================

# ---- 5.1 DENDROGRAM (To choose number of clusters)
linked = linkage(X_scaled, method="ward")

plt.figure(figsize=(10, 5))
dendrogram(linked)
plt.title("Dendrogram (Hierarchical Clustering)")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()

# ---- 5.2 APPLY HIERARCHICAL CLUSTERING
hierarchical = AgglomerativeClustering(
    n_clusters=3,   # choose from dendrogram
    linkage="ward"
)

df["Hierarchical_Cluster"] = hierarchical.fit_predict(X_scaled)


# =====================================================
# 6. DBSCAN CLUSTERING
# =====================================================

dbscan = DBSCAN(
    eps=0.7,        # distance threshold
    min_samples=5
)

df["DBSCAN_Cluster"] = dbscan.fit_predict(X_scaled)


# =====================================================
# 7. VISUALIZATION (FIRST TWO FEATURES)
# =====================================================

plt.figure(figsize=(12, 5))

# Hierarchical
plt.subplot(1, 2, 1)
plt.scatter(
    X.iloc[:, 0],
    X.iloc[:, 1],
    c=df["Hierarchical_Cluster"]
)
plt.title("Hierarchical Clustering")
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])

# DBSCAN
plt.subplot(1, 2, 2)
plt.scatter(
    X.iloc[:, 0],
    X.iloc[:, 1],
    c=df["DBSCAN_Cluster"]
)
plt.title("DBSCAN Clustering")
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])

plt.tight_layout()
plt.show()


# =====================================================
# 8. CLUSTERING EVALUATION
# =====================================================

# Silhouette Score (Only if >1 cluster)
if len(set(df["Hierarchical_Cluster"])) > 1:
    hier_score = silhouette_score(X_scaled, df["Hierarchical_Cluster"])
else:
    hier_score = "Not Applicable"

if len(set(df["DBSCAN_Cluster"])) > 1 and -1 not in set(df["DBSCAN_Cluster"]):
    dbscan_score = silhouette_score(X_scaled, df["DBSCAN_Cluster"])
else:
    dbscan_score = "Not Reliable (Noise Present)"

print("\nSilhouette Scores:")
print("Hierarchical Clustering:", hier_score)
print("DBSCAN:", dbscan_score)


# =====================================================
# 9. SAVE RESULTS
# =====================================================
df.to_csv("advanced_clustered_output.csv", index=False)
print("\nClustered data saved as 'advanced_clustered_output.csv'")
