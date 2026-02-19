import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE  # if installed

# -------------------------------
# 1. LOAD DATA
# -------------------------------
df = pd.read_csv("final_segmented_customers_visualized.csv")

# -------------------------------
# 2. CONFIGURATION
# -------------------------------
SEGMENT_COL = "Segment"

# Automatic target detection
TARGET_COL = None
for col in df.columns:
    if df[col].dtype in ["int64","float64"] and df[col].nunique() == 2 and col.lower() not in ["segment","cluster"]:
        TARGET_COL = col
        print(f"Detected target column: {TARGET_COL}")
        break
if TARGET_COL is None:
    raise ValueError("No binary target column found")

numeric_features = df.select_dtypes(include=["int64","float64"]).drop(columns=[TARGET_COL], errors="ignore")
TEST_SIZE = 0.25
RANDOM_STATE = 42

# -------------------------------
# 3. SEGMENT-WISE GRID SEARCH
# -------------------------------
trained_models = {}

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", "log2"]
}

for segment in df[SEGMENT_COL].unique():
    segment_df = df[df[SEGMENT_COL] == segment]
    X = segment_df[numeric_features.columns]
    y = segment_df[TARGET_COL]

    if y.nunique() < 2 or len(segment_df) < 40:
        print(f"Skipping segment {segment} due to insufficient data")
        continue

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    if 'SMOTE' in globals():  # Only if imblearn installed
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train_final, y_train_final = smote.fit_resample(X_train, y_train)
    else:
        X_train_final, y_train_final = X_train, y_train

    rf = RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        rf, param_grid=param_grid, scoring="roc_auc", cv=3, n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train_final, y_train_final)

    best_rf = grid_search.best_estimator_
    print(f"Best parameters for {segment}: {grid_search.best_params_}")

    y_pred = best_rf.predict(X_test)
    y_prob = best_rf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"{segment} -> Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}, ROC-AUC: {roc:.3f}")

    trained_models[segment] = best_rf
