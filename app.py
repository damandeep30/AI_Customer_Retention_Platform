import streamlit as st
import pandas as pd
import joblib

from src.data_preprocessing import load_customer_data
from src.prediction import load_model, predict_churn
from src.analytics import calculate_churn_rate, churn_by_segment, churn_by_region


# Page settings
st.set_page_config(
    page_title="AI Customer Retention Platform",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI-Powered Customer Intelligence and Retention Platform")
st.write("Analyze customer churn risk and identify retention opportunities.")


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

@st.cache_resource
def get_model():
    return load_model("models/churn_model.pkl")


model = get_model()


# --------------------------------------------------
# Load customer data
# --------------------------------------------------

@st.cache_data
def load_data():
    return load_customer_data("data/customer_data.xlsx")


df = load_data()


# --------------------------------------------------
# Risk factor analysis
# --------------------------------------------------

def get_risk_factors(customer):
    factors = []

    if customer["Satisfaction_Score"] <= 2:
        factors.append("Low satisfaction score")

    if customer["Days_Since_Last_Purchase"] >= 60:
        factors.append("Long time since last purchase")

    if customer["Payment_Failures_90D"] >= 2:
        factors.append("Multiple payment failures")

    if customer["Support_Tickets_90D"] >= 4:
        factors.append("High number of support tickets")

    if customer["App_Logins_30D"] <= 5:
        factors.append("Low app engagement")

    if customer["Transactions_90D"] <= 2:
        factors.append("Low transaction activity")

    if customer["Avg_Response_Hours"] >= 20:
        factors.append("High support response time")

    return factors


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Dashboard",
        "Customer Prediction",
        "Customer Analysis",
        "Model Performance"
    ]
)


# ==================================================
# Dashboard
# ==================================================

if page == "Dashboard":

    st.header("Customer Retention Dashboard")

    total_customers = len(df)
    churned_customers = (df["Churned"] == "Yes").sum()
    churn_rate = calculate_churn_rate(df)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", total_customers)
    col2.metric("Churned Customers", churned_customers)
    col3.metric("Overall Churn Rate", f"{churn_rate:.2f}%")

    st.subheader("Churn by Customer Segment")

    segment_churn = churn_by_segment(df)

    st.bar_chart(
        segment_churn.set_index("Customer_Segment")
    )

    st.subheader("Churn by Region")

    region_churn = churn_by_region(df)

    st.bar_chart(
        region_churn.set_index("Region")
    )


# ==================================================
# Customer Prediction
# ==================================================

elif page == "Customer Prediction":

    st.header("Customer Churn Prediction")

    st.write(
        "Enter customer information to estimate the customer's churn risk."
    )

    age_group = st.selectbox(
        "Age Group",
        sorted(df["Age_Group"].unique())
    )

    region = st.selectbox(
        "Region",
        sorted(df["Region"].unique())
    )

    segment = st.selectbox(
        "Customer Segment",
        sorted(df["Customer_Segment"].unique())
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=1,
        max_value=60,
        value=12
    )

    monthly_spend = st.number_input(
        "Monthly Spend (INR)",
        min_value=605,
        max_value=8996,
        value=4000
    )

    transactions = st.number_input(
        "Transactions in Last 90 Days",
        min_value=0,
        max_value=18,
        value=5
    )

    support_tickets = st.number_input(
        "Support Tickets in Last 90 Days",
        min_value=0,
        max_value=7,
        value=2
    )

    response_hours = st.number_input(
        "Average Response Time (Hours)",
        min_value=1,
        max_value=30,
        value=10
    )

    satisfaction = st.slider(
        "Satisfaction Score",
        min_value=1,
        max_value=5,
        value=3
    )

    app_logins = st.number_input(
        "App Logins in Last 30 Days",
        min_value=0,
        max_value=35,
        value=15
    )

    days_since_purchase = st.number_input(
        "Days Since Last Purchase",
        min_value=1,
        max_value=120,
        value=30
    )

    discount_usage = st.number_input(
        "Discount Usage (%)",
        min_value=0,
        max_value=80,
        value=30
    )

    payment_failures = st.number_input(
        "Payment Failures in Last 90 Days",
        min_value=0,
        max_value=4,
        value=0
    )

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    if st.button("Predict Churn Risk"):

        input_data = pd.DataFrame({
            "Age_Group": [age_group],
            "Region": [region],
            "Customer_Segment": [segment],
            "Tenure_Months": [tenure],
            "Monthly_Spend_INR": [monthly_spend],
            "Transactions_90D": [transactions],
            "Support_Tickets_90D": [support_tickets],
            "Avg_Response_Hours": [response_hours],
            "Satisfaction_Score": [satisfaction],
            "App_Logins_30D": [app_logins],
            "Days_Since_Last_Purchase": [days_since_purchase],
            "Discount_Usage_Pct": [discount_usage],
            "Payment_Failures_90D": [payment_failures]
        })

        prediction = model.predict(input_data)[0]

        # --------------------------------------------------
        # Customer Risk Profile
        # --------------------------------------------------

        st.subheader("Customer Risk Profile")

        if prediction == 1:

            st.error(
                "⚠️ High Churn Risk — Customer may churn."
            )

            risk_factors = get_risk_factors(input_data.iloc[0])

            if risk_factors:

                st.write("**Possible Risk Factors:**")

                for factor in risk_factors:
                    st.write(f"• {factor}")

            else:

                st.write(
                    "No major risk factors identified from the entered information."
                )

            # --------------------------------------------------
            # Retention Recommendation
            # --------------------------------------------------

            st.write("**Suggested Retention Action:**")

            st.info(
                "Contact the customer, understand their concern, and provide "
                "a targeted retention offer or support."
            )

        else:

            st.success(
                "✅ Low Churn Risk — Customer is less likely to churn."
            )

            st.write("**Customer Status:**")

            st.write(
                "The customer is currently classified as low churn risk "
                "based on the model prediction."
            )

            st.write("**Suggested Action:**")

            st.info(
                "Continue regular engagement and monitor future customer activity."
            )


# ==================================================
# Customer Analysis
# ==================================================

elif page == "Customer Analysis":

    st.header("Customer Analysis")

    st.subheader("Dataset Overview")

    st.write(f"Number of Customers: {len(df)}")
    st.write(f"Number of Features: {df.shape[1]}")

    st.subheader("Customer Data")

    st.dataframe(df.head(20))

    st.subheader("Churn Distribution")

    churn_count = df["Churned"].value_counts()

    st.bar_chart(churn_count)


# ==================================================
# Model Performance
# ==================================================

elif page == "Model Performance":

    st.header("Model Performance")

    st.write("Selected Model: **Gradient Boosting Classifier**")

    st.metric("Accuracy", "67.73%")
    st.metric("Precision", "35.56%")
    st.metric("Recall", "12.40%")
    st.metric("F1-Score", "18.39%")

    st.subheader("Why Gradient Boosting?")

    st.write(
        "Gradient Boosting was selected because it achieved the highest "
        "churn recall and F1-score among the tested models."
    )

    st.subheader("Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[282, 29], [113, 16]],
        columns=["Predicted No Churn", "Predicted Churn"],
        index=["Actual No Churn", "Actual Churn"]
    )

    st.dataframe(confusion_matrix)