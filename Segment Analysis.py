# =====================================================
# SEGMENT ANALYSIS & CUSTOMER PROFILING (NO WARNINGS)
# =====================================================

# -------------------------------
# 1. IMPORT LIBRARIES
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Global styling
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["axes.titleweight"] = "bold"


# -------------------------------
# 2. LOAD DATA
# -------------------------------
df = pd.read_csv("advanced_clustered_output.csv")

cluster_col = "Hierarchical_Cluster"

if cluster_col not in df.columns:
    raise ValueError("Cluster column not found.")


# -------------------------------
# 3. SELECT NUMERICAL FEATURES
# -------------------------------
features = (
    df.select_dtypes(include=["int64", "float64"])
      .drop(columns=[cluster_col])
)

print("Features used for analysis:")
print(features.columns.tolist())


# -------------------------------
# 4. SEGMENT NAME MAPPING
# -------------------------------
segment_mapping = {
    0: "Premium Loyalists",
    1: "Value Seekers",
    2: "Low Engagement"
}

df["Segment"] = df[cluster_col].map(segment_mapping)


# -------------------------------
# 5. COLOR PALETTE
# -------------------------------
segment_palette = {
    "Premium Loyalists": "#1f77b4",   # Blue
    "Value Seekers": "#2ca02c",       # Green
    "Low Engagement": "#ff7f0e"       # Orange
}


# =====================================================
# 6. SEGMENT SIZE BAR CHART (FIXED)
# =====================================================
segment_sizes = df["Segment"].value_counts().reset_index()
segment_sizes.columns = ["Segment", "Count"]

plt.figure()
sns.barplot(
    data=segment_sizes,
    x="Segment",
    y="Count",
    hue="Segment",
    palette=segment_palette,
    legend=False
)

plt.title("Customer Distribution by Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=10)
plt.show()


# =====================================================
# 7. CLUSTER SUMMARY HEATMAP
# =====================================================
cluster_summary = (
    df.groupby("Segment")[features.columns]
      .mean()
      .round(2)
)

plt.figure(figsize=(10, 6))
sns.heatmap(
    cluster_summary,
    annot=True,
    cmap="YlGnBu",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Segment Characteristics (Mean Values)")
plt.xlabel("Features")
plt.ylabel("Customer Segment")
plt.show()


# =====================================================
# 8. BOXPLOTS – FEATURE DISTRIBUTION
# =====================================================
for col in features.columns:
    plt.figure()
    sns.boxplot(
        data=df,
        x="Segment",
        y=col,
        hue="Segment",
        palette=segment_palette,
        legend=False
    )

    plt.title(f"{col} Distribution by Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel(col)
    plt.xticks(rotation=10)
    plt.show()


# =====================================================
# 9. VIOLIN PLOTS – BEHAVIOR PATTERNS
# =====================================================
for col in features.columns:
    plt.figure()
    sns.violinplot(
        data=df,
        x="Segment",
        y=col,
        hue="Segment",
        palette=segment_palette,
        inner="quartile",
        legend=False
    )

    plt.title(f"{col} Pattern Across Segments")
    plt.xlabel("Customer Segment")
    plt.ylabel(col)
    plt.xticks(rotation=10)
    plt.show()


# =====================================================
# 10. SEGMENT REPORT
# =====================================================
segment_report = cluster_summary.copy()
segment_report["Segment_Size"] = df["Segment"].value_counts()

print("\nSegment Report:")
print(segment_report)


# =====================================================
# 11. SAVE FINAL OUTPUT
# =====================================================
output_file = "final_segmented_customers_visualized.csv"
df.to_csv(output_file, index=False)

print(f"\n✅ Segmented data saved as: {output_file}")
