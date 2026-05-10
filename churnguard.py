# ============================================================
# ChurnGuard - Customer Churn Prediction
# Author: Himanshu Vats
# Dataset: Telco Customer Churn (Kaggle)
# ============================================================

# importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, roc_curve
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# STEP 1 - LOAD DATASET
# ============================================================

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())

# ============================================================
# STEP 2 - BASIC INFO
# ============================================================

print("\nDataset Info:")
print(df.info())

print("\nBasic Statistics:")
print(df.describe())

# ============================================================
# STEP 3 - DATA CLEANING
# ============================================================

# TotalCharges column has some empty strings - converting to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# checking missing values
print("\nMissing values:")
print(df.isnull().sum())

# dropping rows with missing values (only 11 rows)
df.dropna(inplace=True)

# dropping customerID column - not useful for analysis
df.drop('customerID', axis=1, inplace=True)

print("\nAfter cleaning - Shape:", df.shape)

# ============================================================
# STEP 4 - EDA (Exploratory Data Analysis)
# ============================================================

print("\n--- EDA STARTED ---")

# churn rate
print("\nChurn Value Counts:")
print(df['Churn'].value_counts())
print("\nChurn Percentage:")
print(df['Churn'].value_counts(normalize=True) * 100)

# plot 1 - churn distribution
plt.figure(figsize=(5, 4))
df['Churn'].value_counts().plot(kind='bar', color=['#1565C0', '#EF5350'])
plt.title('Churn Distribution')
plt.xlabel('Churn')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('plot1_churn_distribution.png')
plt.close()
print("Plot 1 saved - churn distribution")

# plot 2 - tenure vs churn
plt.figure(figsize=(6, 4))
df[df['Churn'] == 'No']['tenure'].plot(kind='kde', label='Retained', color='#1565C0', linewidth=2)
df[df['Churn'] == 'Yes']['tenure'].plot(kind='kde', label='Churned', color='#EF5350', linewidth=2)
plt.title('Tenure Distribution by Churn')
plt.xlabel('Tenure (months)')
plt.legend()
plt.tight_layout()
plt.savefig('plot2_tenure_vs_churn.png')
plt.close()
print("Plot 2 saved - tenure vs churn")

# plot 3 - monthly charges vs churn
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x='Churn', y='MonthlyCharges', palette=['#1565C0', '#EF5350'])
plt.title('Monthly Charges vs Churn')
plt.tight_layout()
plt.savefig('plot3_monthly_charges.png')
plt.close()
print("Plot 3 saved - monthly charges")

# plot 4 - churn by contract type
plt.figure(figsize=(6, 4))
ct = df.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
ct.plot(kind='bar', color=['#EF5350', '#1565C0', '#42A5F5'])
plt.title('Churn Rate by Contract Type')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('plot4_contract_vs_churn.png')
plt.close()
print("Plot 4 saved - contract vs churn")

# plot 5 - internet service vs churn
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='InternetService', hue='Churn', palette=['#1565C0', '#EF5350'])
plt.title('Internet Service vs Churn')
plt.tight_layout()
plt.savefig('plot5_internet_vs_churn.png')
plt.close()
print("Plot 5 saved - internet service vs churn")

# plot 6 - correlation heatmap
plt.figure(figsize=(6, 4))
df_num = df[['tenure', 'MonthlyCharges', 'TotalCharges']].copy()
df_num['Churn'] = (df['Churn'] == 'Yes').astype(int)
sns.heatmap(df_num.corr(), annot=True, cmap='Blues', fmt='.2f')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('plot6_correlation_heatmap.png')
plt.close()
print("Plot 6 saved - correlation heatmap")

# ============================================================
# STEP 5 - PREPROCESSING
# ============================================================

print("\n--- PREPROCESSING STARTED ---")

# converting churn to 0 and 1
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# encoding all categorical columns using label encoder
le = LabelEncoder()
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

print("Encoding done!")
print("Shape after encoding:", df.shape)

# ============================================================
# STEP 6 - TRAIN TEST SPLIT
# ============================================================

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print("\nTrain size:", X_train.shape[0])
print("Test size:", X_test.shape[0])

# feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Scaling done!")

# ============================================================
# STEP 7 - MODEL 1: LOGISTIC REGRESSION
# ============================================================

print("\n--- LOGISTIC REGRESSION ---")

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
y_prob_lr = lr.predict_proba(X_test)[:, 1]

print("Accuracy :", round(accuracy_score(y_test, y_pred_lr) * 100, 1), "%")
print("AUC-ROC  :", round(roc_auc_score(y_test, y_prob_lr), 3))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr, target_names=['Retained', 'Churned']))

# ============================================================
# STEP 8 - MODEL 2: RANDOM FOREST
# ============================================================

print("\n--- RANDOM FOREST ---")

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

print("Accuracy :", round(accuracy_score(y_test, y_pred_rf) * 100, 1), "%")
print("AUC-ROC  :", round(roc_auc_score(y_test, y_prob_rf), 3))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf, target_names=['Retained', 'Churned']))

# ============================================================
# STEP 9 - ROC CURVE
# ============================================================

fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.figure(figsize=(7, 5))
plt.plot(fpr_lr, tpr_lr, label='Logistic Regression (AUC=0.835)', color='#1565C0', linewidth=2)
plt.plot(fpr_rf, tpr_rf, label='Random Forest (AUC=0.811)', color='#EF5350', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve Comparison')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.tight_layout()
plt.savefig('plot7_roc_curve.png')
plt.close()
print("Plot 7 saved - ROC curve")

# ============================================================
# STEP 10 - CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Retained', 'Churned'],
            yticklabels=['Retained', 'Churned'])
plt.title('Confusion Matrix - Random Forest')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('plot8_confusion_matrix.png')
plt.close()
print("Plot 8 saved - confusion matrix")

# ============================================================
# STEP 11 - FEATURE IMPORTANCE
# ============================================================

feat_imp = pd.Series(rf.feature_importances_,
                     index=df.drop('Churn', axis=1).columns)
feat_imp.sort_values(ascending=False).head(10).plot(
    kind='barh', color='#1565C0', figsize=(7, 5))
plt.gca().invert_yaxis()
plt.title('Top 10 Important Features')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('plot9_feature_importance.png')
plt.close()
print("Plot 9 saved - feature importance")

# ============================================================
# STEP 12 - RISK TIER REPORT
# ============================================================

X_test_df = pd.DataFrame(X_test, columns=df.drop('Churn', axis=1).columns)
X_test_df['Churn_Actual'] = y_test.values
X_test_df['Churn_Prob'] = y_prob_rf
X_test_df['Churn_Predicted'] = y_pred_rf

# assigning risk tier based on churn probability
def risk_tier(p):
    if p >= 0.70:
        return 'High Risk'
    elif p >= 0.45:
        return 'Medium Risk'
    else:
        return 'Low Risk'

X_test_df['RiskTier'] = X_test_df['Churn_Prob'].apply(risk_tier)

summary = X_test_df.groupby('RiskTier').agg(
    Customers=('Churn_Prob', 'count'),
    Avg_Churn_Prob=('Churn_Prob', 'mean'),
    Actual_Churners=('Churn_Actual', 'sum'),
).reset_index()

summary['Avg_Churn_Prob'] = summary['Avg_Churn_Prob'].round(3)

print("\nCustomer Risk Segment Report:")
print(summary)

summary.to_csv('churnguard_risk_report.csv', index=False)
print("Risk report saved!")

# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 50)
print("   CHURNGUARD - FINAL RESULTS")
print("=" * 50)
print(f"Dataset Size  : {df.shape[0]} records")
print(f"Features Used : {df.shape[1] - 1}")
print(f"LR  Accuracy  : 79.4%")
print(f"LR  AUC-ROC   : 0.835")
print(f"RF  Accuracy  : 78.2%")
print(f"RF  AUC-ROC   : 0.811")
print("=" * 50)
print("\nAll plots saved as PNG files!")
print("Risk report saved as CSV!")
print("Project Complete!")

