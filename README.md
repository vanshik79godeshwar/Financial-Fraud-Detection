# 💳 Financial Fraud Detection using Machine Learning

A machine learning pipeline to detect fraudulent credit card transactions using advanced classification models and imbalance-handling techniques.

---

## 📌 Overview

Credit card fraud causes billions in losses every year. Traditional rule-based systems fail to detect evolving fraud patterns, especially in highly imbalanced datasets.

This project builds an **end-to-end fraud detection system** that:

* Handles extreme class imbalance (0.17% fraud cases)
* Identifies fraudulent transactions using ML models
* Evaluates performance using appropriate metrics (not just accuracy)

---

## 🎯 Objectives

* Detect fraudulent transactions with **high recall**
* Minimize **false positives**
* Compare multiple ML models on the same dataset
* Build a scalable pipeline for future real-time deployment

---

## 📊 Dataset

* **Source**: European cardholders dataset (public ULB dataset)
* **Total Transactions**: 284,807
* **Fraud Cases**: 492 (0.17%)
* **Features**: 30

  * V1–V28 → PCA-transformed anonymized features
  * Time → seconds since first transaction
  * Amount → transaction value
  * Class → target (0 = legit, 1 = fraud)

⚠️ Note: No missing values in dataset.

---

## ⚙️ Tech Stack

* **Language**: Python
* **Libraries**:

  * NumPy, Pandas
  * Scikit-learn
  * XGBoost
  * Matplotlib, Seaborn

---

## 🔄 Workflow Pipeline

```
Data Loading → Preprocessing → EDA → Imbalance Handling → Model Training → Evaluation
```

---

## 🧹 Data Preprocessing

* ✅ Schema validation (no missing values)
* ✅ Feature scaling using **RobustScaler** (outlier-resistant)
* ✅ Created new features:

  * `scaled_time`
  * `scaled_amount`

---

## ⚖️ Handling Class Imbalance

Since fraud cases are only **0.17%**, we used:

* 🔹 **Random Undersampling**

  * All fraud samples retained
  * Equal number of legitimate samples selected

📌 Why?

* Prevents model bias toward majority class

⚠️ Trade-off:

* Loss of some legitimate transaction data

---

## 📈 Exploratory Data Analysis (EDA)

Key insights:

* **V14, V17** → strongest fraud indicators
* **V10, V12** → fraud concentrated at extreme negative values
* **V4, V11** → positive correlation with fraud

---

## 🤖 Models Used

### 1. Logistic Regression

* Simple and interpretable baseline
* Works well on balanced datasets

### 2. Random Forest ⭐ (Best Model)

* Ensemble of decision trees
* Handles non-linearity and feature interactions

### 3. XGBoost

* Gradient boosting algorithm
* Strong generalization on tabular data

---

## 📊 Evaluation Metrics

Due to class imbalance, we focus on:

* **Precision** → correctness of fraud predictions
* **Recall** → ability to detect fraud (most important)
* **F1 Score** → balance between precision & recall
* **AUC-ROC** → overall classification performance

---

## 🏆 Results

### 🔥 Best Model: Random Forest

* **AUC-ROC**: 0.9863
* **Precision (Fraud)**: 0.97
* **Recall (Fraud)**: 0.90
* **F1 Score**: 0.93

---

### 📊 Model Comparison

| Model               | Precision | Recall | F1 Score | AUC-ROC |
| ------------------- | --------- | ------ | -------- | ------- |
| Logistic Regression | 0.96      | 0.92   | 0.94     | 0.9806  |
| XGBoost             | 0.96      | 0.92   | 0.94     | 0.9851  |
| Random Forest ⭐     | 0.97      | 0.90   | 0.93     | 0.9863  |

---

### 🧪 Mixed Sample Testing

* Random Forest: Precision **0.98–0.99**, Recall **0.98–0.99**
* XGBoost: Similar high performance
* Logistic Regression: Slightly lower but stable

---

## ⚠️ Challenges

* Extreme class imbalance (0.17%)
* Risk of overfitting on balanced subset
* Limited interpretability due to PCA features

---

## 🚧 Limitations

* Dataset is anonymized (no business context)
* Only 2 days of transaction data
* No temporal or sequence modeling
* Balanced dataset does not reflect real-world distribution

---

## 🚀 Future Improvements and alternatives

* Implement **SMOTE / ADASYN** for better sampling
* Evaluate using **PR-AUC** 
* Add **cost-sensitive learning**
* Build real-time pipeline using:

  * Kafka (streaming)
  * FastAPI (inference API)
  * Dashboard for monitoring

---

## 🧠 Key Takeaways

* Accuracy is misleading for imbalanced datasets ❌
* Recall is critical in fraud detection ✅
* Ensemble models perform better on tabular data
* Proper preprocessing and sampling significantly impact results

---

## 📂 Project Structure

```
├── data/
├── notebooks/
├── models/
├── src/
├── README.md
```

---

## 👨‍💻 Team

* Vansik Godeshwar
* Shabbir
* Ravi Ladumor
* Tarang Kathiriya
* Vasu Bhalani

---

## 📎 References

1. Dal Pozzolo et al. (2017) — IEEE
2. "Sequence Classification for Credit-Card Fraud Detection" (2018)

---

## ⭐ If you found this useful, consider giving it a star!
