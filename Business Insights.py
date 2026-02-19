# =====================================================
# SEGMENT-WISE RANDOM FOREST WITH BUSINESS INSIGHTS
# =====================================================

# -------------------------------
# 1. IMPORT LIBRARIES
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, classification_report
)

# SMOTE (for imbalanced segments)
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("⚠️ imbalanced-learn not installed. SMOTE will not be applied.")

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
AVG_REVENUE_PER_CUSTOMER = 500  # Change to actual average revenue per customer

# -------------------------------
# 4. AUTOMATIC TARGET DETECTION
# -------------------------------
TARGET_COL = None
for col in df.columns:
    if df[col].dtype in ["int64","float64"] and df[col].nunique()==2 and col.lower() not in ["segment","cluster"]:
        TARGET_COL = col
        print(f"✅ Detected target column: {TARGET_COL}")
        break
if TARGET_COL is None:
    raise ValueError("❌ No binary target column found.")

# -------------------------------
# 5. SELECT FEATURES
# -------------------------------
numeric_features = df.select_dtypes(include=["int64","float64"]).drop(columns=[TARGET_COL], errors="ignore")
print("\nFeatures used for modeling:", numeric_features.columns.tolist())

# -------------------------------
# 6. STORAGE
# -------------------------------
trained_models = {}
feature_importance_all = {}
evaluation_metrics = {}
business_insights = []

# -------------------------------
# 7. GRID SEARCH PARAMETERS
# -------------------------------
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", "log2"]
}

# =====================================================
# 8. TRAIN, EVALUATE, AND CREATE BUSINESS INSIGHTS
# =====================================================
for segment in df[SEGMENT_COL].unique():
    print("\n" + "="*60)
    print(f"Segment: {segment}")
    print("="*60)

    segment_df = df[df[SEGMENT_COL] == segment]
    X = segment_df[numeric_features.columns]
    y = segment_df[TARGET_COL]

    if y.nunique() < 2 or len(segment_df) < 40:
        print("⚠️ Not enough data or only one class. Skipping segment.")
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

    # -------------------------------
    # GRID SEARCH FOR BEST HYPERPARAMETERS
    # -------------------------------
    rf = RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=3,
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X_train_final, y_train_final)
    best_rf = grid_search.best_estimator_
    print(f"Best Parameters: {grid_search.best_params_}")

    # -------------------------------
    # PREDICTIONS & EVALUATION
    # -------------------------------
    y_pred = best_rf.predict(X_test)
    y_prob = best_rf.predict_proba(X_test)[:,1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"Accuracy: {acc:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f} | ROC-AUC: {roc:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    evaluation_metrics[segment] = {
        "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1, "ROC-AUC": roc, "Samples": len(segment_df)
    }

    trained_models[segment] = best_rf

    # -------------------------------
    # FEATURE IMPORTANCE
    # -------------------------------
    fi_df = pd.DataFrame({"Feature": X.columns, "Importance": best_rf.feature_importances_}).sort_values(by="Importance", ascending=False)
    feature_importance_all[segment] = fi_df

    top_fi = fi_df.head(10)
    colors = plt.cm.viridis(np.linspace(0.3,0.9,len(top_fi)))
    plt.figure(figsize=(9,5))
    plt.barh(top_fi["Feature"], top_fi["Importance"], color=colors)
    plt.gca().invert_yaxis()
    plt.title(f"Top Features — {segment}", fontsize=13, fontweight="bold")
    plt.xlabel("Importance")
    plt.grid(axis="x", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()
    plt.close()

    # -------------------------------
    # ROC CURVE
    # -------------------------------
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, color="#1f77b4", linewidth=2.5, label=f"AUC = {roc:.3f}")
    plt.plot([0,1],[0,1], color="gray", linestyle="--")
    plt.fill_between(fpr, tpr, alpha=0.15, color="#1f77b4")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve — {segment}", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    plt.close()

    # -------------------------------
    # SAVE MODEL
    # -------------------------------
    model_path = f"rf_model_{segment.replace(' ','_').lower()}.pkl"
    joblib.dump(best_rf, model_path)
    print(f"✅ Model saved: {model_path}")

    # -------------------------------
    # BUSINESS INSIGHTS
    # -------------------------------
    segment_df['Churn_Prob'] = best_rf.predict_proba(X)[:,1]
    high_risk_count = (segment_df['Churn_Prob'] > 0.7).sum()
    estimated_impact = high_risk_count * AVG_REVENUE_PER_CUSTOMER

    insights = {
        "Segment": segment,
        "High_Risk_Customers": high_risk_count,
        "Estimated_Impact": estimated_impact,
        "Top_Features": top_fi["Feature"].tolist()
    }
    business_insights.append(insights)
    print(f"Business Insight -> High-risk customers: {high_risk_count}, Estimated Impact: ${estimated_impact}")

# =====================================================
# 9. SAVE METRICS, FEATURE IMPORTANCE, AND BUSINESS INSIGHTS
# =====================================================
pd.DataFrame(evaluation_metrics).T.sort_values(by="ROC-AUC", ascending=False).to_csv("segment_evaluation_metrics.csv")
print("\n✅ Segment evaluation metrics saved")

for segment, fi_df in feature_importance_all.items():
    fi_df.to_csv(f"feature_importance_{segment.replace(' ','_').lower()}.csv", index=False)
    print(f"📌 Feature importance saved for {segment}")

pd.DataFrame(business_insights).to_csv("segment_business_insights.csv", index=False)
print("\n✅ Business insights saved: segment_business_insights.csv")
