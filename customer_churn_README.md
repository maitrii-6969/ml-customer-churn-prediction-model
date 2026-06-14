# 📉 Customer Churn Prediction
> End-to-end ML pipeline | Python, Scikit-learn, XGBoost

---

## 📌 Overview
A complete machine learning pipeline to predict customer churn using the **Telco Customer Churn dataset** from Kaggle. The project covers the full data science workflow — EDA, preprocessing, feature engineering, model training, evaluation, and comparison of multiple classifiers.

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas & NumPy | Data manipulation |
| Matplotlib & Seaborn | EDA visualizations |
| Scikit-learn | Logistic Regression, Random Forest, preprocessing |
| XGBoost | Gradient boosting classifier |
| Jupyter Notebook | Development environment |

---

## 📂 Dataset
- **Source:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** ~7,000 customers, 21 features
- **Target:** `Churn` (Yes/No → binary classification)

---

## ⚙️ Pipeline

```
Raw CSV → EDA → Preprocessing → Feature Engineering
        → Train/Test Split → Model Training → Evaluation → Comparison
```

### Steps
| Step | Detail |
|------|--------|
| EDA | Churn rate distribution, correlation heatmap, feature histograms |
| Preprocessing | Handle missing values, encode categoricals, scale numerics |
| Models | Logistic Regression, Random Forest, XGBoost |
| Evaluation | Accuracy, Precision, Recall, F1-Score, Confusion Matrix |
| Tuning | Hyperparameter optimization |

---

## 🚀 How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
jupyter notebook customer_churn_final.ipynb
```

---

## 📊 Results

| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~80% |
| Random Forest | ~82% |
| XGBoost | ~83% |

> XGBoost achieved the best overall F1-score with the least false negatives — critical for churn use cases where missing a churner is costly.

---

## 🔍 Key Findings
- Customers on **month-to-month contracts** churn at significantly higher rates
- **Tenure** is the strongest negative predictor of churn — longer customers stay
- **Electronic check** payment method correlates with higher churn
- **Fiber optic** internet users churn more than DSL users

---

## 👤 Author
**Maitreya Rajesh Tarmale**  
B.Tech Mechatronics & Automation, MIT Manipal  
tarmalemaitreya@gmail.com
