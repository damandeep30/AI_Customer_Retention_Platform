# AI-Powered Customer Intelligence and Retention Platform

## Project Overview

This project is an AI-powered customer intelligence and retention platform designed to identify customers who may be at risk of churn.

The system uses customer transaction, engagement, support, satisfaction, and payment-related data to analyze churn patterns and generate churn-risk predictions.

## Dataset

- Total customers: 2,200
- Total features: 15
- Churned customers: 643
- Non-churned customers: 1,557
- Overall churn rate: 29.23%
- Missing values: 0
- Duplicate records: 0

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- OpenPyXL
- Pytest

## Machine Learning

Three classification models were evaluated:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting

Gradient Boosting was selected as the final model because it achieved the highest churn recall and F1-score among the tested models.

### Gradient Boosting Results

| Metric | Result |
|---|---:|
| Accuracy | 67.73% |
| Precision | 35.56% |
| Recall | 12.40% |
| F1-Score | 18.39% |

The model produced 113 false negatives on the test set, so the current model should be considered a decision-support tool rather than a fully reliable automated churn decision system.

## Application Features

### Dashboard
- Total customer count
- Churned customer count
- Overall churn rate
- Churn by customer segment
- Churn by region

### Customer Prediction
Users can enter customer information and receive a churn-risk prediction.

### Customer Analysis
Displays customer records and churn distribution.

### Model Performance
Displays the selected model and its evaluation metrics.

## Project Structure

```text
AI_Customer_Retention_Project/
│
├── data/
│   └── customer_data.xlsx
│
├── models/
│   └── churn_model.pkl
│
├── src/
│   ├── data_preprocessing.py
│   ├── prediction.py
│   └── analytics.py
│
├── tests/
│   └── test_app.py
│
├── app.py
├── requirements.txt
└── README.md