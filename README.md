<div align="center">

# 🛡️ Real-Time Fraud Detection API & MLOps Architecture

**A production-ready MLOps web service evaluating transactional fraud risks in real-time, featuring custom Scikit-Learn transformers, automated experiment tracking, and a decoupled Streamlit dashboard.**  
*Built with FastAPI, Scikit-Learn, XGBoost, MLflow, Docker, Streamlit, Pytest, and GitHub Actions.*

[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://realtimefraudemlop-na4cnq9rg9awyedh8rhqsw.streamlit.app/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Pipeline-FF9900?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Containerized-Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![CI Pipeline](https://github.com/lintello-10/real_time_fraude_mlop/actions/workflows/ci.yml/badge.svg)](https://github.com/lintello-10/real_time_fraude_mlop/actions)
[![Render](https://img.shields.io/badge/Status-Live%20on%20Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://real-time-fraude-mlop.onrender.com/docs)

</div>

---
> **⚠️ Notice for Evaluators:** The backend API is hosted on a free cloud instance. If it has been inactive, **it may take approximately 50 seconds to spin up and respond to the first request**. Please be patient on your first call! ⏱️

## 🚀 Live Demos & Documentation
* **🔗 [Test the Live API Documentation (Swagger UI)](https://real-time-fraude-mlop.onrender.com/docs)**
* **🌐 [Access the Live Streamlit Frontend App](https://realtimefraudemlop-na4cnq9rg9awyedh8rhqsw.streamlit.app/)**

---

## 📌 Project Overview
In financial transactions, detecting fraudulent behaviors instantly is vital to protect platforms and users against malicious activities. This project covers the **complete end-to-end MLOps lifecycle**—from exploratory data analysis and custom feature engineering to automated training pipelines, a multi-model production API, containerization, and a real-time streaming simulation dashboard.

### 🏛️ Architecture & MLOps Approach
* **Decoupled Architecture:** The system separates backend inference from the user experience. Business and machine learning logic is encapsulated inside a secure **FastAPI** service, containerized via **Docker**, and deployed on **Render**. The **Streamlit dashboard (`app_dashboard.py`)** acts as a lightweight client interacting remotely with the cloud API via HTTP requests.
* **Custom Scikit-Learn Transformers:** To ensure data integrity between training and inference, custom features (`IsNight`, `AmountPerDistance`) are engineered cleanly inside custom classes (`FraudFeatureEngineer(BaseEstimator, TransformerMixin)`) embedded directly into serialized pipelines.
* **Multi-Model Pipelines:** The backend manages and exposes different serialized model pipelines (`baseline_pipeline.pkl`, `logistic_pipeline.pkl`, and `xgboost_pipeline.pkl`) for comparative performance and robust risk evaluation.

---

## 📊 Model Evaluation & Comparative Performance

To ensure methodological rigor, we implemented a side-by-side performance comparison between a baseline model (**Logistic Regression**) and an advanced non-linear model (**XGBoost**). Both pipelines integrate data preprocessing steps and are version-tracked via **MLflow**.

### 📈 Comparative ROC Curves
![Model Comparison - ROC Curves](reports/model_comparison_roc.png)

> **🔬 Note on Scientific Rigor & Dataset Context:** 
> The evaluation metrics reflect a high ROC-AUC score due to the clean structural properties of the target distribution in the dataset. This setup primarily demonstrates robust MLOps pipeline automation, clean baseline-versus-model comparison principles, and production readiness rather than complex noise simulation.

### 📋 Detailed Classification Reports

#### 🔹 Logistic Regression (Baseline)
```text
              precision    recall  f1-score   support

           0       1.00      1.00      1.00      1916
           1       0.99      0.96      0.98        84

    accuracy                           1.00      2000
   macro avg       0.99      0.98      0.99      2000
weighted avg       1.00      1.00      1.00      2000

ROC-AUC: 1.0000
```
### 🔹 XGBOOST Classifier
```text
precision    recall  f1-score   support

           0       1.00      1.00      1.00      1916
           1       1.00      0.99      0.99        84

    accuracy                           1.00      2000
   macro avg       1.00      0.99      1.00      2000
weighted avg       1.00      1.00      1.00      2000

ROC-AUC: 1.0000
```
---

### 🔍 Feature Importance (XGBoost) :
To interpret the decision-making process of the non-linear model, the relative weights of transformed features are automatically extracted from the pipeline and logged as artifacts in MLflow.

![Feature Importance chart](reports/feature_importance.png)

---

## 💼 Business Impact & Value
Implementing an automated real-time fraud detection system yields critical organizational benefits:
* **Risk Mitigation & Loss Prevention:** Instantly intercepting fraudulent transactions before they are fully processed saves significant financial resources and reduces chargeback rates.
* **Operational Efficiency:** Automating the risk-scoring process drastically reduces manual transaction reviews, allowing fraud-analyst teams to focus solely on complex edge cases.
* **Enhanced Customer Trust:** Minimizing false positives ensures legitimate users experience friction-free transactions, preserving customer satisfaction and retention.
* **Scalability:** The decoupled MLOps architecture scales effortlessly to handle high-frequency transaction streams without degrading user experience.

---

## 🛠️ Tech Stack
* **Core Language:** Python 3.9+
* **API Framework:** FastAPI, Uvicorn
* **Frontend & Visualization:** Streamlit, Matplotlib, Seaborn, Requests
* **Machine Learning & Tracking:** XGBoost, Scikit-Learn, Pandas, NumPy, Joblib, MLflow
* **Testing & CI/CD:** Pytest, GitHub Actions
* **MLOps & DevOps:** Docker, Git/GitHub, Render
---
### 📁 Project Structure
```text
real_time_fraude_mlop/
│
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions automated CI/CD pipeline workflow configuration
│
├── data/                          # Datasets and tracking storage
│   ├── creditcard.csv             # Transaction dataset
│   └── history.json               # Simulation history logs
│
├── models/                        # Serialized production models (.pkl pipelines)
│   ├── logistic_pipeline.pkl
│   └── xgboost_pipeline.pkl
│
├── notebook/                      # Exploratory Data Analysis
│   └── 01_exploratory_analysis.ipynb
│
├── reports/                       # Generated evaluation outputs and figures
│   ├── model_comparison_roc.png   # Comparative ROC curves artifact
│   └── feature_importance.png     # XGBoost top 10 feature importances chart
│
├── src/                           # Source code modules
│   ├── api.py                     # FastAPI application endpoints and model inference logic
│   ├── app_dashboard.py           # Streamlit interactive frontend & real-time simulation UI
│   ├── preprocessing.py           # Custom transformer class: FraudFeatureEngineer(BaseEstimator, TransformerMixin)
│   ├── train.py                   # Model training, multi-model evaluation, and pipeline serialization script
│   ├── streaming_sim.py           # Real-time transaction streaming simulation utilities
│   └── __init__.py                # Package initialization
│
├── .dockerignore                  # Files excluded from Docker build context
├── .gitignore                     # Untracked files configuration for Git
├── docker-compose.yml             # Multi-container orchestration setup
├── Dockerfile                     # Instructions for building the container image
├── mlflow.db                      # MLflow tracking database
├── requirements.txt               # Project python dependencies
└── README.md                      # Project documentation
```
