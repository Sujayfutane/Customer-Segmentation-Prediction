# =====================================================
# SEGMENT-WISE RANDOM FOREST MODELS (FINAL VERSION)
# =====================================================

# -------------------------------
# 1. IMPORT LIBRARIES
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve
)

# -------------------------------
# SAFE SMOTE IMPORT
# -------------------------------
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
    print("✅ SMOTE available")
except ImportError:
    SMOTE_AVAILABLE = False
    print("⚠️ SMOTE not installed — using class_weight balancing")

import joblib


# -------------------------------
# 2. LOAD DATA
# -------------------------------
df = pd.read_csv("final_segmented_customers_visualized.csv")

print("Dataset Shape:", df.shape)
print(df.head())


# -------------------------------
# 3. CONFIGURATION
# -------------------------------
SEGMENT_COL = "Segment"
TEST_SIZE = 0.25
RANDOM_STATE = 42


# =====================================================
# 4. AUTOMATIC TARGET DETECTION
# =====================================================
def detect_target_column(dataframe):
    for col in dataframe.columns:
        if dataframe[col].dtype in ["int64", "float64"]:
            if dataframe[col].nunique() == 2 and col.lower() not in ["segment", "cluster"]:
                print(f"✅ Detected target column: {col}")
                return col
    raise ValueError("❌ No valid binary target column found.")

TARGET_COL = detect_target_column(df)


# -------------------------------
# 5. FEATURE SELECTION
# -------------------------------
numeric_features = (
    df.select_dtypes(include=["int64", "float64"])
      .drop(columns=[TARGET_COL], errors="ignore")
)

print("\nFeatures used for modeling:")
print(numeric_features.columns.tolist())


# -------------------------------
# 6. STORAGE
# -------------------------------
model_results = {}
trained_models = {}
feature_importance_all = {}


# =====================================================
# 7. TRAIN MODEL PER SEGMENT
# =====================================================
for segment in df[SEGMENT_COL].unique():

    print("\n" + "=" * 60)
    print(f"Training model for segment: {segment}")
    print("=" * 60)

    segment_df = df[df[SEGMENT_COL] == segment]

    X = segment_df[numeric_features.columns]
    y = segment_df[TARGET_COL]

    # Safety checks
    if y.nunique() < 2 or len(segment_df) < 40:
        print("⚠️ Not enough data or only one class. Skipping.")
        continue

    # ---------------------------
    # Train-test split
    # ---------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # ---------------------------
    # SMOTE (TRAIN ONLY)
    # ---------------------------
    if SMOTE_AVAILABLE:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train_final, y_train_final = smote.fit_resample(X_train, y_train)
        print("Class distribution after SMOTE:")
        print(pd.Series(y_train_final).value_counts())
    else:
        X_train_final, y_train_final = X_train, y_train

    # ---------------------------
    # RANDOM FOREST MODEL
    # ---------------------------
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=10,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    rf.fit(X_train_final, y_train_final)

    # ---------------------------
    # PREDICTIONS
    # ---------------------------
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    # ---------------------------
    # EVALUATION
    # ---------------------------
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"Accuracy: {accuracy:.3f}")
    print(f"ROC-AUC : {roc_auc:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    model_results[segment] = {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "samples": len(segment_df)
    }

    trained_models[segment] = rf

    # ---------------------------
    # FEATURE IMPORTANCE (COLORED)
    # ---------------------------
    fi_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": rf.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    feature_importance_all[segment] = fi_df

    top_fi = fi_df.head(10)
    colors = plt.cm.Blues_r(np.linspace(0.3, 0.9, len(top_fi)))

    plt.figure(figsize=(9, 5))
    plt.barh(
        top_fi["Feature"],
        top_fi["Importance"],
        color=colors
    )
    plt.gca().invert_yaxis()
    plt.xlabel("Feature Importance", fontsize=11)
    plt.title(f"Top 10 Important Features — {segment}", fontsize=13, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()
    plt.close()

    # ---------------------------
    # ROC CURVE (COLORED)
    # ---------------------------
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure(figsize=(6, 6))
    plt.plot(
        fpr, tpr,
        color="#ff7f0e",
        linewidth=2.5,
        label=f"ROC Curve (AUC = {roc_auc:.3f})"
    )
    plt.plot(
        [0, 1], [0, 1],
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="Random Classifier"
    )
    plt.fill_between(fpr, tpr, alpha=0.15, color="#ff7f0e")

    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title(f"ROC Curve — {segment}", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    plt.close()

    # ---------------------------
    # SAVE MODEL
    # ---------------------------
    model_path = f"rf_model_{segment.replace(' ', '_').lower()}.pkl"
    joblib.dump(rf, model_path)
    print(f"✅ Model saved: {model_path}")


# =====================================================
# 8. MODEL COMPARISON SUMMARY
# =====================================================
results_df = pd.DataFrame(model_results).T
results_df = results_df.sort_values(by="roc_auc", ascending=False)

print("\n📊 SEGMENT-WISE MODEL PERFORMANCE")
print(results_df)

results_df.to_csv("segment_model_performance.csv")
print("\n✅ Performance summary saved")


# =====================================================
# 9. SAVE FEATURE IMPORTANCE FILES
# =====================================================
for segment, fi_df in feature_importance_all.items():
    file_name = f"feature_importance_{segment.replace(' ', '_').lower()}.csv"
    fi_df.to_csv(file_name, index=False)
    print(f"📌 Feature importance saved: {file_name}")
