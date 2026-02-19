# =====================================================
# SEGMENT-WISE RANDOM FOREST MODELS WITH EVALUATION
# =====================================================

# -------------------------------
# 1. IMPORT LIBRARIES
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, classification_report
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
    print("⚠️ SMOTE not installed — class_weight='balanced' will be used")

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
# 5. SELECT FEATURES
# -------------------------------
numeric_features = df.select_dtypes(include=["int64", "float64"]).drop(columns=[TARGET_COL], errors="ignore")
print("\nFeatures used for modeling:", numeric_features.columns.tolist())

# -------------------------------
# 6. STORAGE
# -------------------------------
trained_models = {}
feature_importance_all = {}
evaluation_metrics = {}

# =====================================================
# 7. TRAIN AND EVALUATE PER SEGMENT
# =====================================================
for segment in df[SEGMENT_COL].unique():
    print("\n" + "="*60)
    print(f"Training and evaluating segment: {segment}")
    print("="*60)

    segment_df = df[df[SEGMENT_COL] == segment]
    X = segment_df[numeric_features.columns]
    y = segment_df[TARGET_COL]

    if y.nunique() < 2 or len(segment_df) < 40:
        print("⚠️ Not enough data or only one class. Skipping.")
        continue

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # SMOTE
    if SMOTE_AVAILABLE:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train_final, y_train_final = smote.fit_resample(X_train, y_train)
        print("Class distribution after SMOTE:", pd.Series(y_train_final).value_counts().to_dict())
    else:
        X_train_final, y_train_final = X_train, y_train

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_split=10,
        class_weight="balanced", random_state=RANDOM_STATE
    )
    rf.fit(X_train_final, y_train_final)

    # Predictions
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"\nAccuracy: {acc:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f} | ROC-AUC: {roc:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    evaluation_metrics[segment] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": roc,
        "Samples": len(segment_df)
    }

    trained_models[segment] = rf

    # ---------------------------
    # FEATURE IMPORTANCE (COLORED)
    # ---------------------------
    fi_df = pd.DataFrame({"Feature": X.columns, "Importance": rf.feature_importances_}).sort_values(by="Importance", ascending=False)
    feature_importance_all[segment] = fi_df

    top_fi = fi_df.head(10)
    colors = plt.cm.Blues_r(np.linspace(0.3, 0.9, len(top_fi)))

    plt.figure(figsize=(9, 5))
    plt.barh(top_fi["Feature"], top_fi["Importance"], color=colors)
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
    plt.plot(fpr, tpr, color="#ff7f0e", linewidth=2.5, label=f"ROC Curve (AUC = {roc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.5, label="Random Classifier")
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
# 8. SAVE METRICS SUMMARY
# =====================================================
metrics_df = pd.DataFrame(evaluation_metrics).T.sort_values(by="ROC-AUC", ascending=False)
metrics_df.to_csv("segment_evaluation_metrics.csv")
print("\n📊 Segment evaluation metrics saved: segment_evaluation_metrics.csv")
print(metrics_df)

# =====================================================
# 9. SAVE FEATURE IMPORTANCE FILES
# =====================================================
for segment, fi_df in feature_importance_all.items():
    file_name = f"feature_importance_{segment.replace(' ', '_').lower()}.csv"
    fi_df.to_csv(file_name, index=False)
    print(f"📌 Feature importance saved: {file_name}")
