import pandas as pd


def load_customer_data(file_path):
    """Load customer data from an Excel file."""
    df = pd.read_excel(file_path)
    return df


def validate_customer_data(df):
    """Check basic data quality."""

    validation = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_customer_ids": int(df["Customer_ID"].nunique())
    }

    return validation