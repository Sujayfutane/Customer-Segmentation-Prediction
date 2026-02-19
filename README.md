Customer Segmentation & Prediction
Overview

This project performs customer segmentation using clustering techniques and builds segment-wise predictive models to estimate churn or target behavior. The pipeline includes feature analysis, model evaluation, hyperparameter tuning, and business insights, enabling data-driven decisions for retention, upselling, and revenue optimization.

The workflow covers:

Data Preprocessing & Exploration

Clustering – K-Means, Hierarchical, DBSCAN

Segment Analysis – Feature importance, profiles, and visualization

Segment-wise Random Forest Models – With SMOTE and Grid Search

Model Evaluation – Accuracy, Precision, Recall, F1-score, ROC-AUC

Business Insights – High-risk customers, estimated impact, and recommended strategies

Dataset

The project uses a customer dataset (final_segmented_customers_visualized.csv) with the following structure:

Segment – Assigned segment from clustering

Target – Binary target column (e.g., churn, conversion)

Numeric features – Customer attributes like Age, Income, Tenure, Purchase Frequency, etc.

Ensure the CSV file is in the same directory as the scripts.

Folder Structure
Customer_Segmentation_Prediction/
│
├── final_segmented_customers_visualized.csv
├── Cluster_Analysis.ipynb
├── Segment_Analysis.py
├── Prediction_Models.py
├── Hyperparameter_Tuning.py
├── Model_Evaluation.py
├── segment_metrics.csv
├── segment_business_insights.csv
├── feature_importance_<segment>.csv
├── rf_model_<segment>.pkl
└── README.md

Requirements

Install the required Python packages in a virtual environment:

# Activate your venv first (Windows example)
.\.venv\Scripts\activate

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn joblib

Step 1: Clustering

Objective: Segment customers into distinct groups.

Techniques used: K-Means, Hierarchical Clustering, DBSCAN

Optimal cluster selection: Elbow method for K-Means

Silhouette Scores:

Algorithm	Score
Hierarchical Clustering	0.296
DBSCAN	Not reliable

Output: Customer segments assigned in Segment column of the dataset.

Step 2: Segment Analysis

Objective: Analyze clusters and define profiles.

Visualizations:

Boxplots & violin plots for numeric features

Colored barplots for segment averages

Insights include top contributing features per segment.

Code improvements:

Added color palettes for better visualization

Deprecated warnings removed using hue assignment in Seaborn

Step 3: Segment-wise Random Forest Models

Objective: Predict target behavior per segment.

Steps:

Automatic target detection

SMOTE applied to imbalanced segments

Grid Search for hyperparameter tuning

Train-test split (25% test size, stratified)

Evaluation metrics per segment:

Accuracy, Precision, Recall, F1-score, ROC-AUC

Visualization:

Feature importance (top 10 features)

ROC curves per segment (and combined)

Output: Saved models (rf_model_<segment>.pkl) and CSVs:

segment_metrics.csv → Evaluation metrics

feature_importance_<segment>.csv → Top features

Step 4: Business Insights

Objective: Translate model predictions into actionable business strategies.

High-risk customers: Predicted probability > 0.7

Estimated business impact: High-risk count × Average revenue per customer

Recommended strategies per segment:

Retention campaigns for high-risk

Upsell/loyalty programs for low-risk segments

Output: segment_business_insights.csv includes:

Segment name

High-risk customer count

Estimated impact

Top features driving predictions

Recommended strategy

Step 5: Execution

Run the main scripts in order:

# Activate virtual environment first
.\.venv\Scripts\activate

# 1. Cluster Analysis
python Cluster_Analysis.py

# 2. Segment Analysis & Visualizations
python Segment_Analysis.py

# 3. Train segment-wise Random Forest models
python Prediction_Models.py

# 4. Hyperparameter tuning (if separated)
python Hyperparameter_Tuning.py

# 5. Model evaluation and business insights
python Model_Evaluation.py

Results & Visualization

Feature importance per segment

ROC curves (individual & combined)

Business insights summary table

Saved models for deployment

Sample business insight output:

Segment	High_Risk_Customers	Estimated_Impact	Top_Features	Recommended_Strategy
A	12	6000	[Age, Tenure, Income]	Retention Campaign
B	5	2500	[Purchase_Freq, Recency]	Upsell / Loyalty
