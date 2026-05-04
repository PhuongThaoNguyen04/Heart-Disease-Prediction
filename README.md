# ❤️ Heart Disease Prediction using Machine Learning

## 📌 Project Overview
This project presents a comparative study of machine learning models for predicting cardiovascular disease using clinical data. The goal is to identify models that achieve high predictive performance while maintaining interpretability and fairness.

---

## 🎯 Objectives
- Build a reproducible machine learning pipeline
- Compare multiple classification models
- Perform hyperparameter tuning
- Evaluate using robust metrics (ROC-AUC, Precision, Recall, F1-score)
- Improve interpretability using SHAP
- Analyse fairness across demographic groups
- Deploy a working prediction system using Streamlit

---

## 📊 Dataset
- **Source:** UCI Heart Disease Dataset
- **Samples:** 920 patients
- **Features:** 16 clinical attributes
- Includes:
  - Demographic (age, sex)
  - Clinical (cholesterol, blood pressure, heart rate)
  - Diagnostic indicators

⚠️ The dataset contains missing values and class imbalance.

---

## ⚙️ Methodology

### 🔹 Data Preprocessing
- Missing value imputation (median & most frequent)
- One-hot encoding for categorical features
- Standard scaling for numerical features
- Pipeline implemented using **Scikit-learn**

---

### 🔹 Models Evaluated
- Logistic Regression
- K-Nearest Neighbours (KNN)
- Decision Tree
- Support Vector Machine (SVM)
- Random Forest
- AdaBoost
- XGBoost
- LightGBM

---

### 🔹 Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- **ROC-AUC (Primary Metric)**

---

## 📈 Results

- Ensemble models (Random Forest, XGBoost) achieved the best performance
- Random Forest showed strong baseline results
- XGBoost provided robust generalisation and class separation

📊 Key Insight:
> Ensemble methods outperform classical models in capturing complex cardiovascular risk patterns.

---

## 🔧 Hyperparameter Tuning
- Performed using **GridSearchCV**
- Optimised:
  - Number of estimators
  - Tree depth
  - Learning rate
- Improved model stability and reduced overfitting

---

## 🔍 Explainability (SHAP)

SHAP (SHapley Additive exPlanations) was used to:
- Identify important features
- Explain model predictions
- Provide both global and local interpretability

📌 Key drivers:
- Age
- Cholesterol
- Heart rate

---

## ⚖️ Fairness Analysis

The model was evaluated across gender groups:

- Female accuracy significantly higher
- Male performance lower

⚠️ This indicates potential **dataset bias** and highlights the importance of ethical AI in healthcare.

---

## 🌐 Deployment

A **Streamlit web application** was developed to demonstrate real-time predictions.

### Features:
- User input for patient data
- Predicts probability of heart disease
- Displays results instantly

---
## 🚀 How to Run the Project

### 1. Clone the repository
```bash
git clone https://github.com/PhuongThaoNguyen04/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
``` 

### 3. Run Streamlit app
```bash
streamlit run app.py
```
---
## 📸 Screenshots

## Model comparision (ROC curve)

<img width="1599" height="626" alt="ROC curve" src="https://github.com/user-attachments/assets/02b34655-d493-4c2a-b3da-8b72edf99b4a" />

## SHAP explaination plot

<img width="451" height="377" alt="SHAP" src="https://github.com/user-attachments/assets/e29d39f4-35ca-41f0-b27b-c9c0358be27b" />

## Streamlit app interface

