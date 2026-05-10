# ChurnGuard - Customer Churn Prediction

A machine learning project to predict which telecom customers are likely to churn (leave the company).

---

## About the Project

In this project I used a real telecom dataset from Kaggle to build a churn prediction system. I performed data cleaning, exploratory data analysis, and trained two machine learning models to predict customer churn. I also built a Streamlit web app where you can upload the dataset and see everything in one place.

---

## Results

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic Regression | 79.4% | 0.835 |
| Random Forest | 78.2% | 0.811 |

---

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

---

## Dataset

Dataset used: **Telco Customer Churn**  
Source: [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
File name: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

> Note: Dataset is not included in this repo. Please download it from Kaggle and place it in the same folder before running.

---

## Files in this Project

```
ChurnGuard/
├── churnguard_app.py     # Streamlit web app
├── ChurnGuard.ipynb      # Jupyter Notebook with full analysis
├── churnguard.py         # Python script (direct run)
├── requirements.txt      # Required libraries
└── README.md             # Project info
```

---

## How to Run

**Step 1 - Install libraries**
```
pip install -r requirements.txt
```

**Step 2 - Run Streamlit App**
```
streamlit run churnguard_app.py
```

**Step 3 - Or run Python script directly**
```
python churnguard.py
```

**Step 4 - Or open Jupyter Notebook**
```
jupyter notebook ChurnGuard.ipynb
```

---

## What I did in this project

- Loaded and cleaned real telecom data (7043 records)
- Handled missing values and encoded categorical columns
- Performed EDA with 6 different plots
- Trained Logistic Regression and Random Forest models
- Compared models using Accuracy and AUC-ROC
- Built a Risk Tier report (High / Medium / Low Risk customers)
- Built a Streamlit app with 4 tabs - Overview, EDA, Model Results, Risk Predictor

---

## Author

**Himanshu Vats**  
GitHub: [github.com/Himanshu12vats](https://github.com/Himanshu12vats)  
LinkedIn: [linkedin.com/in/himanshu-vats-792155292](https://www.linkedin.com/in/himanshu-vats-792155292)
