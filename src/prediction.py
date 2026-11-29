import joblib
import pandas as pd


def load_model(model_path):
    """Load the trained churn model."""
    return joblib.load(model_path)


def predict_churn(model, customer_data):
    """Predict whether a customer is likely to churn."""

    prediction = model.predict(customer_data)[0]

    if prediction == 1:
        return "High Churn Risk"
    else:
        return "Low Churn Risk"