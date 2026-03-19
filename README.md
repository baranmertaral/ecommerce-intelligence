# 🛒 E-Commerce Intelligence System

An end-to-end machine learning system that predicts customer churn and purchase conversion, generates automated business actions, and validates decisions through A/B testing — all wrapped in an interactive Streamlit dashboard.

> Built to simulate a real-world product feature, not just a standalone model.

---

## 🎯 Problem Statement

E-commerce businesses lose significant revenue due to customer churn and low conversion rates. This system provides:
- **Early warning** for customers at risk of churning
- **Conversion probability** scoring for targeting
- **Automated action recommendations** per customer
- **Statistical validation** of business decisions

---

## 🏗️ System Architecture
```
Raw Data (1M+ transactions)
        ↓
Data Cleaning & Feature Engineering
        ↓
    RFM Analysis
        ↓
┌──────────────────────┐
│  Churn Model (LR)    │  AUC: 0.778
│  Conversion Model    │  AUC: 0.806
│  (XGBoost)           │
└──────────────────────┘
        ↓
   Action Engine
(Rule-based + ML hybrid)
        ↓
   A/B Testing Module
(Statistical significance)
        ↓
  Streamlit Dashboard
```

---

## 📊 Dataset

**UCI Online Retail II Dataset**
- 1,067,371 transactions
- 5,283 unique customers (after cleaning)
- Period: 2009–2011
- Source: Kaggle / UCI ML Repository

---

## 🔧 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.13 |
| ML | scikit-learn, XGBoost |
| Data | pandas, numpy |
| Visualization | matplotlib, Streamlit |
| Statistics | scipy, statsmodels |
| Version Control | Git, GitHub |

---

## 📁 Project Structure
```
ecommerce-intelligence/
│
├── data/                    # Processed datasets & models
├── notebooks/
│   ├── 01_data_processing   # Cleaning, RFM, feature engineering
│   ├── 02_ml_models         # Churn & conversion models
│   ├── 03_action_engine     # Business decision logic
│   └── 04_ab_testing        # Statistical experiment
├── dashboard/
│   └── app.py               # Streamlit dashboard
└── README.md
```

---

## 🤖 Models

### Churn Prediction
- **Definition:** Customer inactive after training period cutoff
- **Algorithm:** Logistic Regression (best performer)
- **AUC:** 0.778
- **Key insight:** Recency and frequency are the strongest predictors

### Conversion Prediction
- **Definition:** Customer makes purchase in next 30 days
- **Algorithm:** XGBoost
- **AUC:** 0.806
- **Note:** Class imbalance handled via undersampling

---

## 🎯 Action Engine

Rule-based + model-based hybrid system:

| Condition | Action |
|---|---|
| Churn > 70% + High Value | VIP Retention Campaign |
| Churn > 70% | Retention Campaign (10% discount) |
| Churn 40-70% | Re-engagement (personalized recommendations) |
| Churn < 40% + High Value | Upsell (premium products) |
| Frequency ≥ 5 | Loyalty Program |
| Otherwise | Activation Campaign |

---

## 🧪 A/B Testing Results

Tested the 10% discount retention campaign:

| Metric | Value |
|---|---|
| Group A (Control) | 15.5% conversion |
| Group B (Discount) | 19.9% conversion |
| Lift | +28.4% |
| P-value | 0.0123 |
| Significant? | ✅ Yes (p < 0.05) |

---

## 🚀 How to Run
```bash
# Install dependencies
pip install pandas numpy scikit-learn xgboost streamlit scipy statsmodels matplotlib

# Run the dashboard
cd dashboard
streamlit run app.py
```

---

## 💡 Key Learnings

- Avoided **data leakage** by using temporal train/test split instead of random split
- Logistic Regression outperformed XGBoost on churn — simpler models win with limited features
- A/B test showed statistically significant lift, validating the discount strategy

---

## 👤 Author

**Baran Mert Aral**  
Data Scientist  
[LinkedIn](https://www.linkedin.com/in/baranmertaral) | [GitHub](https://github.com/baranmertaral)