# Heart Disease Prediction - MLOps Project

## 1. Project Overview

This project focuses on developing a Machine Learning and MLOps workflow for heart disease prediction.
The project uses machine learning algorithms to predict the presence of heart disease based on patient health-related features.
The main objective is to implement an end-to-end MLOps workflow, including model development, experiment tracking, data versioning, deployment, automation, and model monitoring.

## 2. Project Objectives

- Develop a machine learning prediction model.
- Perform data preprocessing and exploratory data analysis.
- Train and evaluate machine learning models.
- Track experiments using MLflow.
- Implement data and model versioning using DVC.
- Maintain source code using Git and GitHub.
- Deploy the model using FastAPI.
- Containerize the application using Docker.
- Implement CI/CD using GitHub Actions.
- Monitor model performance and data drift.

## 3. Dataset

The project uses a heart disease dataset containing patient-related features.
The dataset is stored in the `data/` directory.
DVC will be used to track dataset versions.

## 4. Machine Learning Models

The following models were implemented:

1. Random Forest
2. XGBoost

## 5. Model Evaluation Results

| Metric | Random Forest | XGBoost |
| Accuracy | 83.70% | 85.33% |
| Precision | 84.62% | 84.40% |
| Recall | 86.27% | 90.20% |
| F1-score | 85.44% | 87.20% |
| ROC-AUC | 92.75% | 93.16% |

XGBoost achieved the highest accuracy and ROC-AUC among the two models.

## 6. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- MLflow
- Git
- GitHub
- DVC
- FastAPI
- Docker
- GitHub Actions
- Evidently AI

## 7. Project Structure

Heart-Disease/
│
├── data/
│   ├── heart_disease_uci.csv
│   └── README.md
│
├── notebooks/
│   └── heart_disease_walkthrough.ipynb
│
├── models/
│
├── requirements.txt
│
└── README.md
```

## 8. Experiment Tracking

MLflow is used to track machine learning experiments, parameters, evaluation metrics, and model artifacts.

Two successful experiment runs were recorded for Random Forest and XGBoost.

## 9. Future Implementation

The following MLOps components will be implemented:

- DVC data and model versioning
- FastAPI model deployment
- Docker containerization
- GitHub Actions CI/CD automation
- Model monitoring and data drift detection

## 10. Author

MLOps Academic Assignment

## 11. Project Repository

https://github.com/expertslink99/Heart-Disease
