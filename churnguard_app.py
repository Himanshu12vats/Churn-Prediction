import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report, confusion_matrix, roc_curve)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnGuard",
    page_icon="🔴",
    layout="wide"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F0F4FF; }
    .block-container { padding-top: 1.5rem; }

    .title-box {
        background: linear-gradient(135deg, #1A1A2E, #1565C0);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .title-box h1 { color: white; font-size: 2.5rem; margin: 0; }
    .title-box p  { color: #90CAF9; font-size: 1rem; margin: 0.3rem 0 0 0; }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        border-left: 5px solid #1565C0;
    }
    .metric-card h2 { color: #1565C0; font-size: 2rem; margin: 0; }
    .metric-card p  { color: #666; font-size: 0.85rem; margin: 0.2rem 0 0 0; }

    .section-header {
        background: linear-gradient(90deg, #1565C0, #42A5F5);
        color: white;
        padding: 0.6rem 1.2rem;
        border-radius: 8px;
        font-size: 1.1rem;
        font-weight: bold;
        margin: 1.5rem 0 1rem 0;
    }

    .risk-high   { background:#FFEBEE; border-left:5px solid #EF5350; padding:0.8rem; border-radius:8px; }
    .risk-medium { background:#FFF8E1; border-left:5px solid #FFA726; padding:0.8rem; border-radius:8px; }
    .risk-low    { background:#E8F5E9; border-left:5px solid #66BB6A; padding:0.8rem; border-radius:8px; }

    .stTabs [data-baseweb="tab"] {
        font-size: 1rem;
        font-weight: 600;
        color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="title-box">
    <h1>🔴 ChurnGuard</h1>
    <p>Customer Churn Prediction & Retention Intelligence | by Himanshu Vats</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR — FILE UPLOAD
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/combo-chart.png", width=80)
    st.title("📂 Upload Dataset")
    uploaded_file = st.file_uploader("Upload Telco CSV file", type=["csv"])
    st.markdown("---")
    st.markdown("**👤 Made by:** Himanshu Vats")
    st.markdown("**🔗 GitHub:** [Himanshu12vats](https://github.com/Himanshu12vats)")
    st.markdown("**💼 LinkedIn:** [Profile](https://www.linkedin.com/in/himanshu-vats-792155292)")
    st.markdown("---")
    st.info("Upload the Telco Customer Churn CSV from Kaggle to get started!")

# ─────────────────────────────────────────────
# MAIN LOGIC
# ─────────────────────────────────────────────
if uploaded_file is None:
    st.markdown("""
    <div style='text-align:center; padding: 3rem; background:white; border-radius:15px; margin-top:2rem;'>
        <h2 style='color:#1565C0;'>👈 Upload your CSV file to begin</h2>
        <p style='color:#888;'>Dataset: <b>WA_Fn-UseC_-Telco-Customer-Churn.csv</b> from Kaggle</p>
        <p style='color:#888;'>Link: kaggle.com/datasets/blastchar/telco-customer-churn</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
# LOAD & CLEAN DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    df.drop('customerID', axis=1, inplace=True)
    return df

df_raw = load_data(uploaded_file)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "📈 EDA",
    "🤖 Model Results",
    "🎯 Risk Predictor"
])

# ══════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">📋 Dataset Overview</div>', unsafe_allow_html=True)

    churn_rate = (df_raw['Churn'].value_counts(normalize=True)['Yes'] * 100)
    avg_tenure = df_raw['tenure'].mean()
    avg_charge = df_raw['MonthlyCharges'].mean()
    total      = len(df_raw)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><h2>{total:,}</h2><p>Total Customers</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><h2>{churn_rate:.1f}%</h2><p>Churn Rate</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><h2>{avg_tenure:.0f}mo</h2><p>Avg Tenure</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><h2>${avg_charge:.0f}</h2><p>Avg Monthly Charge</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">🗃️ Raw Data Preview</div>', unsafe_allow_html=True)
    st.dataframe(df_raw.head(10), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**📐 Shape:**")
        st.write(f"Rows: {df_raw.shape[0]} | Columns: {df_raw.shape[1]}")
    with col2:
        st.markdown("**❓ Missing Values:**")
        st.write(df_raw.isnull().sum().sum())

# ══════════════════════════════════════════════
# TAB 2 — EDA
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📈 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    # Plot 1 — Churn Distribution
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Churn Distribution**")
        fig, ax = plt.subplots(figsize=(5,4))
        counts = df_raw['Churn'].value_counts()
        ax.pie(counts, labels=['Retained','Churned'],
               autopct='%1.1f%%', colors=['#1565C0','#EF5350'],
               startangle=90)
        ax.set_title('Churn Distribution', fontweight='bold')
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown("**Tenure vs Churn**")
        fig, ax = plt.subplots(figsize=(5,4))
        df_raw[df_raw.Churn=='No']['tenure'].plot(kind='kde', ax=ax, label='Retained', color='#1565C0', linewidth=2)
        df_raw[df_raw.Churn=='Yes']['tenure'].plot(kind='kde', ax=ax, label='Churned', color='#EF5350', linewidth=2)
        ax.set_title('Tenure Distribution', fontweight='bold')
        ax.set_xlabel('Tenure (months)')
        ax.legend()
        st.pyplot(fig); plt.close()

    # Plot 2 — Contract & Charges
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Churn Rate by Contract Type**")
        fig, ax = plt.subplots(figsize=(5,4))
        ct = df_raw.groupby('Contract')['Churn'].apply(lambda x: (x=='Yes').mean()*100)
        ax.bar(ct.index, ct.values, color=['#EF5350','#1565C0','#42A5F5'])
        ax.set_title('Churn Rate by Contract', fontweight='bold')
        ax.set_ylabel('Churn Rate (%)')
        ax.tick_params(axis='x', labelsize=9)
        st.pyplot(fig); plt.close()

    with col4:
        st.markdown("**Monthly Charges vs Churn**")
        fig, ax = plt.subplots(figsize=(5,4))
        sns.boxplot(data=df_raw, x='Churn', y='MonthlyCharges',
                    palette=['#1565C0','#EF5350'], ax=ax)
        ax.set_title('Monthly Charges vs Churn', fontweight='bold')
        st.pyplot(fig); plt.close()

    # Plot 3 — Internet & Payment
    col5, col6 = st.columns(2)
    with col5:
        st.markdown("**Churn by Internet Service**")
        fig, ax = plt.subplots(figsize=(5,4))
        is_ct = df_raw.groupby('InternetService')['Churn'].apply(lambda x: (x=='Yes').mean()*100)
        ax.bar(is_ct.index, is_ct.values, color=['#42A5F5','#EF5350','#66BB6A'])
        ax.set_title('Churn by Internet Service', fontweight='bold')
        ax.set_ylabel('Churn Rate (%)')
        st.pyplot(fig); plt.close()

    with col6:
        st.markdown("**Correlation Heatmap**")
        fig, ax = plt.subplots(figsize=(5,4))
        df_num = df_raw[['tenure','MonthlyCharges','TotalCharges']].copy()
        df_num['Churn'] = (df_raw['Churn']=='Yes').astype(int)
        sns.heatmap(df_num.corr(), annot=True, cmap='Blues', fmt='.2f', ax=ax)
        ax.set_title('Correlation Heatmap', fontweight='bold')
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════
# PREPROCESSING + MODEL (shared across tab3 & tab4)
# ══════════════════════════════════════════════
@st.cache_resource
def train_models(df):
    df_model = df.copy()
    df_model['Churn'] = (df_model['Churn'] == 'Yes').astype(int)

    le = LabelEncoder()
    for col in df_model.select_dtypes(include='object').columns:
        df_model[col] = le.fit_transform(df_model[col])

    X = df_model.drop('Churn', axis=1)
    y = df_model['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_sc, y_train)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_sc, y_train)

    return lr, rf, scaler, X_test_sc, y_test, X.columns.tolist(), X_train_sc

lr, rf, scaler, X_test_sc, y_test, feature_cols, X_train_sc = train_models(df_raw)

# ══════════════════════════════════════════════
# TAB 3 — MODEL RESULTS
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">🤖 Model Training & Evaluation</div>', unsafe_allow_html=True)

    y_pred_lr = lr.predict(X_test_sc)
    y_prob_lr = lr.predict_proba(X_test_sc)[:,1]
    y_pred_rf = rf.predict(X_test_sc)
    y_prob_rf = rf.predict_proba(X_test_sc)[:,1]

    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><h2>{round(accuracy_score(y_test,y_pred_lr)*100,1)}%</h2><p>LR Accuracy</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h2>{round(roc_auc_score(y_test,y_prob_lr),3)}</h2><p>LR AUC-ROC</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h2>{round(accuracy_score(y_test,y_pred_rf)*100,1)}%</h2><p>RF Accuracy</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><h2>{round(roc_auc_score(y_test,y_prob_rf),3)}</h2><p>RF AUC-ROC</p></div>', unsafe_allow_html=True)

    st.markdown("")

    # ROC + Confusion Matrix
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**ROC Curve Comparison**")
        fig, ax = plt.subplots(figsize=(6,4))
        fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
        fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
        ax.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC={round(roc_auc_score(y_test,y_prob_lr),3)})', color='#1565C0', linewidth=2)
        ax.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={round(roc_auc_score(y_test,y_prob_rf),3)})', color='#EF5350', linewidth=2)
        ax.plot([0,1],[0,1],'k--')
        ax.set_title('ROC Curves', fontweight='bold')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.legend(fontsize=9)
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown("**Confusion Matrix — Random Forest**")
        fig, ax = plt.subplots(figsize=(6,4))
        cm = confusion_matrix(y_test, y_pred_rf)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Retained','Churned'],
                    yticklabels=['Retained','Churned'])
        ax.set_title('Confusion Matrix', fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        st.pyplot(fig); plt.close()

    # Feature Importance
    st.markdown("**Top 10 Feature Importances — Random Forest**")
    fig, ax = plt.subplots(figsize=(10,4))
    feat_imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False).head(10)
    feat_imp.plot(kind='barh', color='#1565C0', ax=ax)
    ax.invert_yaxis()
    ax.set_title('Top 10 Important Features', fontweight='bold')
    ax.set_xlabel('Importance Score')
    st.pyplot(fig); plt.close()

    # Classification Report
    st.markdown("**Classification Report — Random Forest**")
    report = classification_report(y_test, y_pred_rf,
                                   target_names=['Retained','Churned'],
                                   output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

# ══════════════════════════════════════════════
# TAB 4 — RISK PREDICTOR
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">🎯 Customer Risk Predictor</div>', unsafe_allow_html=True)
    st.markdown("Fill in customer details to predict churn risk 👇")

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure         = st.slider("Tenure (months)", 1, 72, 12)
        monthly        = st.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0)
        total          = st.number_input("Total Charges ($)", 0.0, 9000.0, monthly*tenure)

    with col2:
        contract       = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet       = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        payment        = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

    with col3:
        tech_support   = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        senior         = st.selectbox("Senior Citizen", ["No", "Yes"])
        paperless      = st.selectbox("Paperless Billing", ["Yes", "No"])

    if st.button("🔍 Predict Churn Risk", use_container_width=True):

        # Build input matching training columns
        df_model_temp = df_raw.copy()
        df_model_temp['Churn'] = (df_model_temp['Churn']=='Yes').astype(int)
        le2 = LabelEncoder()
        encoders = {}
        for col in df_model_temp.select_dtypes(include='object').columns:
            df_model_temp[col] = le2.fit_transform(df_model_temp[col])
            encoders[col] = dict(zip(
                df_raw[col].unique(),
                LabelEncoder().fit(df_raw[col]).transform(df_raw[col].unique())
            ))

        # Re-fit encoders properly
        encoders2 = {}
        for col in df_raw.select_dtypes(include='object').columns:
            le_temp = LabelEncoder()
            le_temp.fit(df_raw[col])
            encoders2[col] = le_temp

        # Map user inputs
        input_dict = {col: [0] for col in feature_cols}
        input_dict['tenure']         = [tenure]
        input_dict['MonthlyCharges'] = [monthly]
        input_dict['TotalCharges']   = [total]

        # Encode categoricals safely
        def safe_encode(encoder, val):
            try: return encoder.transform([val])[0]
            except: return 0

        if 'Contract' in encoders2:       input_dict['Contract']        = [safe_encode(encoders2['Contract'], contract)]
        if 'InternetService' in encoders2: input_dict['InternetService'] = [safe_encode(encoders2['InternetService'], internet)]
        if 'PaymentMethod' in encoders2:   input_dict['PaymentMethod']   = [safe_encode(encoders2['PaymentMethod'], payment)]
        if 'TechSupport' in encoders2:     input_dict['TechSupport']     = [safe_encode(encoders2['TechSupport'], tech_support)]
        if 'PaperlessBilling' in encoders2:input_dict['PaperlessBilling']= [safe_encode(encoders2['PaperlessBilling'], paperless)]
        if 'SeniorCitizen' in input_dict:  input_dict['SeniorCitizen']   = [1 if senior=="Yes" else 0]

        input_df = pd.DataFrame(input_dict)[feature_cols]
        input_sc = scaler.transform(input_df)
        prob     = rf.predict_proba(input_sc)[0][1]

        st.markdown("---")
        st.markdown("### 🎯 Prediction Result")

        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            st.markdown(f'<div class="metric-card"><h2>{prob*100:.1f}%</h2><p>Churn Probability</p></div>', unsafe_allow_html=True)
        with col_r2:
            st.markdown(f'<div class="metric-card"><h2>{(1-prob)*100:.1f}%</h2><p>Retention Probability</p></div>', unsafe_allow_html=True)
        with col_r3:
            if prob >= 0.70:
                risk = "🔴 High Risk"
            elif prob >= 0.45:
                risk = "🟡 Medium Risk"
            else:
                risk = "🟢 Low Risk"
            st.markdown(f'<div class="metric-card"><h2>{risk}</h2><p>Risk Tier</p></div>', unsafe_allow_html=True)

        st.markdown("")
        if prob >= 0.70:
            st.markdown('<div class="risk-high"><b>⚠️ High Churn Risk!</b> — Immediate retention action recommended. Offer contract upgrade or discount.</div>', unsafe_allow_html=True)
        elif prob >= 0.45:
            st.markdown('<div class="risk-medium"><b>⚡ Medium Churn Risk</b> — Monitor closely. Consider loyalty rewards or proactive support outreach.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="risk-low"><b>✅ Low Churn Risk</b> — Customer is likely to stay. Focus on upselling opportunities.</div>', unsafe_allow_html=True)
