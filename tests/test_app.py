import pandas as pd
from src.data_preprocessing import load_customer_data, validate_customer_data
from src.analytics import calculate_churn_rate


def test_dataset_load():
    df = load_customer_data("data/customer_data.xlsx")

    assert len(df) == 2200
    assert len(df.columns) == 15


def test_data_validation():
    df = load_customer_data("data/customer_data.xlsx")
    validation = validate_customer_data(df)

    assert validation["rows"] == 2200
    assert validation["columns"] == 15
    assert validation["missing_values"] == 0
    assert validation["duplicate_rows"] == 0
    assert validation["unique_customer_ids"] == 2200


def test_churn_rate():
    df = load_customer_data("data/customer_data.xlsx")
    churn_rate = calculate_churn_rate(df)

    assert round(churn_rate, 2) == 29.23

def test_churn_prediction():
    from src.prediction import load_model, predict_churn

    model = load_model("models/churn_model.pkl")

    customer = pd.DataFrame({
        "Age_Group": ["25-34"],
        "Region": ["North"],
        "Customer_Segment": ["Growth"],
        "Tenure_Months": [12],
        "Monthly_Spend_INR": [4000],
        "Transactions_90D": [5],
        "Support_Tickets_90D": [2],
        "Avg_Response_Hours": [10],
        "Satisfaction_Score": [3],
        "App_Logins_30D": [15],
        "Days_Since_Last_Purchase": [30],
        "Discount_Usage_Pct": [30],
        "Payment_Failures_90D": [0]
    })

    result = predict_churn(model, customer)

    assert result in ["High Churn Risk", "Low Churn Risk"]


def test_invalid_dataset_path():
    import pytest

    with pytest.raises(FileNotFoundError):
        load_customer_data("data/invalid_file.xlsx")