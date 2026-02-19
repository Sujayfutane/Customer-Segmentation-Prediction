# ============================================
# K-MEANS CLUSTERING WITH CSV DATA
# ============================================

# -------------------------------
# 1. IMPORT LIBRARIES
# -------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# -------------------------------
# 2. LOAD DATA FROM CSV
# -------------------------------
# Replace with your CSV file path
file_path = "customer_churn.csv"

df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)
print(df.head())


# -------------------------------
# 3. SELECT NUMERICAL FEATURES
# -------------------------------
# Automatically select numeric columns
X = df.select_dtypes(include=["int64", "float64"])

if X.shape[1] < 2:
    raise ValueError("K-Means requires at least two numerical features.")

print("\nSelected Features:")
print(X.columns)


# -------------------------------
# 4. HANDLE MISSING VALUES
# -------------------------------
# Fill missing values with column mean
X = X.fillna(X.mean())


# -------------------------------
# 5. FEATURE SCALING (IMPORTANT)
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# -------------------------------
# 6. ELBOW METHOD
# -------------------------------
inertia = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42
    )
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)


# -------------------------------
# 7. PLOT ELBOW CURVE
# -------------------------------
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertia, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")
plt.grid(True)
plt.show()


# -------------------------------
# 8. APPLY K-MEANS (CHOOSE K)
# -------------------------------
optimal_k = 3  # Change based on elbow plot

kmeans_final = KMeans(
    n_clusters=optimal_k,
    init="k-means++",
    random_state=42
)

clusters = kmeans_final.fit_predict(X_scaled)

df["Cluster"] = clusters


# -------------------------------
# 9. VISUALIZATION (2 FEATURES)
# -------------------------------
if X.shape[1] >= 2:
    plt.figure(figsize=(8, 5))
    plt.scatter(
        df[X.columns[0]],
        df[X.columns[1]],
        c=df["Cluster"]
    )

    # Plot centroids
    centroids = scaler.inverse_transform(kmeans_final.cluster_centers_)
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        marker="X",
        s=200
    )

    plt.xlabel(X.columns[0])
    plt.ylabel(X.columns[1])
    plt.title("K-Means Clustering Result")
    plt.grid(True)
    plt.show()


# -------------------------------
# 10. SAVE CLUSTERED DATA
# -------------------------------
output_file = "clustered_output.csv"
df.to_csv(output_file, index=False)

print(f"\nClustered data saved to: {output_file}")

print("\nCluster Counts:")
print(df["Cluster"].value_counts())
