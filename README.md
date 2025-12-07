##Interpreting Complex Models in Healthcare  
## Pima Indians Diabetes Prediction (Interpretability Analysis)

This project implements a complete machine learning workflow for healthcare model interpretability using the **Pima Indians Diabetes Dataset** from Kaggle.  
The goal is to train a predictive model and apply multiple interpretability techniques so clinical stakeholders can understand *why* the model makes each decision.


---

## 🩺 Problem Overview

Healthcare practitioners require **transparent and trustworthy ML models**.  
Black-box models (e.g., boosted trees, neural networks) may achieve high accuracy but cannot be deployed safely without interpretability.

This project addresses:

- Feature importance (model-specific + model-agnostic)
- Partial Dependence Plots (PDP)
- Individual Conditional Expectation (ICE)
- Evaluation metrics for clinical decision support

---

## 📊 Dataset Description

**Dataset:** Pima Indians Diabetes Database  
**Source:** https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database  

The dataset includes 768 patient records and 8 clinical features:

- Pregnancies  
- Glucose  
- BloodPressure  
- SkinThickness  
- Insulin  
- BMI  
- DiabetesPedigreeFunction  
- Age  
- **Outcome** (target: 1 = diabetic, 0 = non-diabetic)


