import pandas as pd


def calculate_churn_rate(df):
    """Calculate overall customer churn rate."""

    total_customers = len(df)
    churned_customers = (df["Churned"] == "Yes").sum()

    churn_rate = (churned_customers / total_customers) * 100

    return churn_rate


def churn_by_segment(df):
    """Calculate churn rate by customer segment."""

    result = (
        df.groupby("Customer_Segment")["Churned"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    return result


def churn_by_region(df):
    """Calculate churn rate by region."""

    result = (
        df.groupby("Region")["Churned"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    return result