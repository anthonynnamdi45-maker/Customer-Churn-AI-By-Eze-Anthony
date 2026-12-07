import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
# Load trained machine learning files

# Load trained machine learning files

# Locate project files

BASE_DIR = Path(__file__).resolve().parent

# Load trained machine learning files

model = joblib.load(BASE_DIR / 'customer_churn_model.pkl')
scaler = joblib.load(BASE_DIR / 'customer_churn_scaler.pkl')
feature_names = joblib.load(BASE_DIR / 'customer_churn_features.pkl')
threshold = joblib.load(BASE_DIR / 'customer_churn_threshold.pkl')
st.success("Customer Churn AI Model Loaded Successfully!")
# Load Customer Dataset
@st.cache_data
def load_customer_data():
    return pd.read_csv(
        BASE_DIR / "Data" / "Telco-Customer-Churn.csv"
    )

    return pd.read_csv(csv_path)

df_dashboard = load_customer_data()

# Calculate Business Metrics

total_customers = len(df_dashboard)

churned_customers = (
    df_dashboard["Churn"] == "Yes"
).sum()

retained_customers = (
    df_dashboard["Churn"] == "No"
).sum()

churn_rate = (
    churned_customers / total_customers
) * 100

retention_rate = (
    retained_customers / total_customers
) * 100
# Application title and introduction

st.title("Customer Churn Prediction & Intelligence System")

st.subheader("AI-Powered Customer Retention Intelligence")

st.write(
    "This application uses Machine Learning to identify "
    "customers who may be likely to discontinue their services."
)

st.divider()
st.header("Customer Information")
# PROFESSIONAL EXECUTIVE DASHBOARD

st.divider()

st.header("Executive Business Intelligence Dashboard")

st.write(
    "A comprehensive overview of customer retention "
    "and churn performance."
)

# Key Performance Indicators

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

with col2:
    st.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

with col3:
    st.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

with col4:
    st.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

st.divider()

# Customer Distribution

st.subheader("Customer Retention Overview")

chart_data = pd.DataFrame({
    "Customer Category": ["Retained", "Churned"],
    "Number of Customers": [
        retained_customers,
        churned_customers
    ]
})

st.bar_chart(
    chart_data.set_index("Customer Category")
)

st.caption(
    "Source: IBM Telco Customer Churn Dataset"
)
# CONTRACT ANALYSIS

st.divider()

st.subheader("Customer Churn by Contract Type")

contract_churn = pd.crosstab(
    df_dashboard["Contract"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

contract_churn = contract_churn.round(2)

st.bar_chart(
    contract_churn[["Yes", "No"]]
)

st.caption(
    "Analysis of customer churn and retention across contract types."
)
st.divider()
# PAYMENT METHOD ANALYSIS

st.divider()

st.subheader("Customer Churn by Payment Method")

payment_churn = pd.crosstab(
    df_dashboard["PaymentMethod"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

payment_churn = payment_churn.round(2)

st.bar_chart(
    payment_churn[["Yes", "No"]]
)

st.caption(
    "Analysis of customer churn and retention across payment methods."
)
st.write(
    "Enter the customer's details below to assess "
    "their likelihood of leaving the service."
)
# CUSTOMER TENURE ANALYSIS

st.divider()

st.subheader("Customer Churn by Tenure")

df_dashboard["Tenure Group"] = pd.cut(
    df_dashboard["tenure"],
    bins=[0, 12, 24, 48, 60, 72],
    labels=[
        "0–12 Months",
        "13–24 Months",
        "25–48 Months",
        "49–60 Months",
        "61–72 Months"
    ]
)

tenure_churn = pd.crosstab(
    df_dashboard["Tenure Group"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

tenure_churn = tenure_churn.round(2)

st.bar_chart(
    tenure_churn[["Yes", "No"]]
)
st.caption(
    "Analysis of customer churn and retention across tenure groups."
)

# EXECUTIVE BUSINESS INSIGHTS

st.divider()

st.header("Executive Business Insights")

st.divider()
# EXECUTIVE KPI DASHBOARD

total_customers = len(df_dashboard)

customers_lost = (
    df_dashboard["Churn"] == "Yes"
).sum()

customers_retained = (
    df_dashboard["Churn"] == "No"
).sum()

overall_churn_rate = (
    customers_lost / total_customers
) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

col2.metric(
    "Customers Lost",
    f"{customers_lost:,}"
)

col3.metric(
    "Overall Churn Rate",
    f"{overall_churn_rate:.2f}%"
)

col4.metric(
    "Customers Retained",
    f"{customers_retained:,}"
)
# Identify highest churn categories

highest_contract = contract_churn["Yes"].idxmax()
contract_rate = contract_churn["Yes"].max()

highest_payment = payment_churn["Yes"].idxmax()
payment_rate = payment_churn["Yes"].max()

highest_tenure = tenure_churn["Yes"].idxmax()
tenure_rate = tenure_churn["Yes"].max()

st.subheader("Key Findings")

st.info(
    f"Contract Insight: {highest_contract} contracts "
    f"have the highest churn rate at {contract_rate:.2f}%."
)

st.info(
    f"Payment Insight: {highest_payment} users "
    f"have the highest churn rate at {payment_rate:.2f}%."
)

st.info(
    f"Tenure Insight: Customers in the {highest_tenure} "
    f"group have the highest churn rate at {tenure_rate:.2f}%."
)

st.success(
    "These findings can help management develop "
    "targeted customer retention strategies."
)
# CUSTOMER RETENTION OPPORTUNITIES

st.subheader("Customer Retention Opportunities")

st.warning(
    f"Contract Focus: Prioritize retention campaigns "
    f"for customers on {highest_contract} contracts, "
    f"with a churn rate of {contract_rate:.2f}%."
)

st.warning(
    f"Payment Focus: Investigate customer experience "
    f"among users paying through {highest_payment}, "
    f"which has a churn rate of {payment_rate:.2f}%."
)

st.warning(
    f"Tenure Focus: Develop loyalty programs for "
    f"customers in the {highest_tenure} group, "
    f"where churn reaches {tenure_rate:.2f}%."
)

st.success(
    "Recommended Strategy: Use targeted retention "
    "campaigns, customer engagement, loyalty rewards, "
    "and proactive customer support."
)


# CUSTOMER RETENTION OPPORTUNITIES

st.subheader("Customer Retention Opportunities")

st.warning(
    f"Contract Focus: Prioritize retention campaigns "
    f"for customers on {highest_contract} contracts, "
    f"with a churn rate of {contract_rate:.2f}%."
)

st.warning(
    f"Payment Focus: Investigate customer experience "
    f"among users paying through {highest_payment}, "
    f"which has a churn rate of {payment_rate:.2f}%."
)

st.warning(
    f"Tenure Focus: Develop loyalty programs for "
    f"customers in the {highest_tenure} group, "
    f"where churn reaches {tenure_rate:.2f}%."
)

st.success(
    "Recommended Strategy: Use targeted retention "
    "campaigns, customer engagement, loyalty rewards, "
    "and proactive customer support."
)

st.divider()
 
# INTERNET SERVICE ANALYSIS

st.divider()

st.subheader("Customer Churn by Internet Service")

internet_churn = pd.crosstab(
    df_dashboard["InternetService"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

internet_churn = internet_churn.round(2)

st.bar_chart(
    internet_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention across internet service types."
)
# MONTHLY CHARGES ANALYSIS

st.divider()

st.subheader("Customer Churn by Monthly Charges")

df_dashboard["Monthly Charges Group"] = pd.cut(
    df_dashboard["MonthlyCharges"],
    bins=[0, 30, 60, 90, 120, 150],
    labels=[
        "₦0–30",
        "₦31–60",
        "₦61–90",
        "₦91–120",
        "Above 120"
    ]
)

monthly_charges_churn = pd.crosstab(
    df_dashboard["Monthly Charges Group"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

monthly_charges_churn = monthly_charges_churn.round(2)

st.bar_chart(
    monthly_charges_churn[["Yes", "No"]]
)

st.caption(
    "Analysis of customer churn across monthly billing groups."
)
# SENIOR CITIZEN CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Senior Citizen Status")

df_dashboard["Senior Citizen Group"] = df_dashboard["SeniorCitizen"].map({
    0: "Non-Senior Citizens",
    1: "Senior Citizens"
})

senior_churn = pd.crosstab(
    df_dashboard["Senior Citizen Group"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

senior_churn = senior_churn.round(2)

st.bar_chart(
    senior_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn between senior and non-senior citizens."
)
# GENDER CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Gender")

gender_churn = pd.crosstab(
    df_dashboard["gender"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

gender_churn = gender_churn.round(2)

st.bar_chart(
    gender_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention between male and female customers."
)
# DEPENDENTS CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Dependents")

dependents_churn = pd.crosstab(
    df_dashboard["Dependents"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

dependents_churn = dependents_churn.round(2)

st.bar_chart(
    dependents_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention between customers with and without dependents."
)
# PARTNER STATUS CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Partner Status")

partner_churn = pd.crosstab(
    df_dashboard["Partner"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

partner_churn = partner_churn.round(2)

st.bar_chart(
    partner_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention between customers with and without partners."
)
# PHONE SERVICE CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Phone Service")

phone_churn = pd.crosstab(
    df_dashboard["PhoneService"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

phone_churn = phone_churn.round(2)

st.bar_chart(
    phone_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention between customers with and without phone service."
)
# ONLINE SECURITY CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Online Security")

security_churn = pd.crosstab(
    df_dashboard["OnlineSecurity"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

security_churn = security_churn.round(2)

st.bar_chart(
    security_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention based on online security subscription."
)
# TECHNICAL SUPPORT CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Technical Support")

support_churn = pd.crosstab(
    df_dashboard["TechSupport"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

support_churn = support_churn.round(2)

st.bar_chart(
    support_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention based on technical support subscription."
)
# ONLINE BACKUP CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Online Backup")

backup_churn = pd.crosstab(
    df_dashboard["OnlineBackup"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

backup_churn = backup_churn.round(2)

st.bar_chart(
    backup_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention based on online backup subscription."
)
# DEVICE PROTECTION CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Device Protection")

protection_churn = pd.crosstab(
    df_dashboard["DeviceProtection"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

protection_churn = protection_churn.round(2)

st.bar_chart(
    protection_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention based on device protection subscription."
)
# STREAMING TV CHURN ANALYSIS

st.divider()

st.subheader("Customer Churn by Streaming TV")

streaming_tv_churn = pd.crosstab(
    df_dashboard["StreamingTV"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

streaming_tv_churn = streaming_tv_churn.round(2)

st.bar_chart(
    streaming_tv_churn[["Yes", "No"]]
)

st.caption(
    "Comparison of customer churn and retention based on Streaming TV subscription."
)
# STREAMING MOVIES CHURN ANALYSIS

st.subheader("Streaming Movies Churn Analysis")

movies_churn = pd.crosstab(
    df_dashboard["StreamingMovies"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

movies_churn = movies_churn.round(2)

st.bar_chart(
    movies_churn[["Yes", "No"]]
)

st.caption(
    "Analysis of customer churn and retention based on Streaming Movies subscription."
)

st.divider()
# PAYMENT METHOD CHURN ANALYSIS

st.subheader("Payment Method Churn Analysis")

payment_churn = pd.crosstab(
    df_dashboard["PaymentMethod"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

payment_churn = payment_churn.round(2)

st.bar_chart(
    payment_churn[["Yes", "No"]]
)

st.caption(
    "Analysis of customer churn and retention across different payment methods."
)

st.divider()
# CONTRACT TYPE CHURN ANALYSIS

st.subheader("Contract Type Churn Analysis")

contract_churn = pd.crosstab(
    df_dashboard["Contract"],
    df_dashboard["Churn"],
    normalize="index"
) * 100

contract_churn = contract_churn.round(2)

st.bar_chart(
    contract_churn[["Yes", "No"]]
)

st.caption(
    "Analysis of customer churn and retention across different contract types."
)

st.divider()
# ==========================================
# KEY CHURN DRIVERS ANALYSIS
# ==========================================

st.header("Key Churn Drivers Analysis")

st.write(
    "Identifying customer categories with the highest "
    "churn rates to support targeted retention strategies."
)

churn_features = [
    "Contract",
    "PaymentMethod",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaperlessBilling",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "OnlineBackup",
    "DeviceProtection",
    "StreamingTV",
    "StreamingMovies"
]

driver_results = []

for feature in churn_features:

    if feature in df_dashboard.columns:

        churn_rate = (
            df_dashboard.groupby(feature)["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
        )

        for category, rate in churn_rate.items():

            driver_results.append({
                "Factor": feature,
                "Category": str(category),
                "Churn Rate (%)": round(rate, 2)
            })

drivers_df = pd.DataFrame(driver_results)

drivers_df = drivers_df.sort_values(
    by="Churn Rate (%)",
    ascending=False
)

st.subheader("Highest Churn Risk Categories")

st.bar_chart(
    drivers_df.head(10).set_index(
        "Factor"
    )[["Churn Rate (%)"]]
)

st.dataframe(
    drivers_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Ranking of customer categories by observed churn rate."
)

st.divider()
# Customer Information Form

# Customer Information Form
# ==========================================
# CUSTOMER PORTFOLIO RISK DISTRIBUTION
# =========================================
# python
# ==========================================
# ==========================================
# CALCULATE PORTFOLIO PREDICTIONS
# ==========================================

portfolio_data = df_dashboard.copy()

# Remove columns the model was not trained on
portfolio_data = portfolio_data.drop(
    columns=[
        "customerID",
        "Churn",
        "Monthly Charges Group",
        "Senior Citizen Group"
    ],
    errors="ignore"
)

# Fix TotalCharges if it is stored as text (common in the Telco dataset)
if "TotalCharges" in portfolio_data.columns:
    portfolio_data["TotalCharges"] = pd.to_numeric(
        portfolio_data["TotalCharges"], errors="coerce"
    ).fillna(0)

# Encode the same way as in your notebook, then match the training columns
portfolio_encoded = pd.get_dummies(portfolio_data)

portfolio_encoded = portfolio_encoded.reindex(
    columns=feature_names,      # your saved features list
    fill_value=0
)

# Scale and predict
# Scale only the columns the scaler was trained on
scaler_columns = list(scaler.feature_names_in_)

portfolio_scaled = portfolio_encoded.copy()

portfolio_scaled[scaler_columns] = scaler.transform(
    portfolio_encoded[scaler_columns]
)

portfolio_probabilities = model.predict_proba(portfolio_scaled)[:, 1]
# CREATE PORTFOLIO RESULTS

portfolio_results = pd.DataFrame({
    "Churn Probability (%)": (
        portfolio_probabilities * 100
    ).round(2)
})

portfolio_results["Risk Category"] = pd.cut(
    portfolio_probabilities,
    bins=[-0.001, 0.30, 0.60, 1.001],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)
# CUSTOMER RETENTION PRIORITIZATION
# ==========================================

st.divider()

st.header("Customer Retention Prioritization")

st.write(
    "Identifying and ranking customers who require "
    "retention intervention based on AI-predicted churn risk."
)

# Create retention priority assessment

retention_priority = portfolio_results.copy()

# Assign priority levels

def assign_priority(probability):

    if probability >= 60:
        return "URGENT"

    elif probability >= 30:
        return "HIGH"

    else:
        return "NORMAL"


retention_priority["Retention Priority"] = (
    retention_priority["Churn Probability (%)"]
    .apply(assign_priority)
)

# Recommend retention actions

def recommend_action(priority):

    if priority == "URGENT":
        return "Immediate intervention and personalised retention offer"

    elif priority == "HIGH":
        return "Contact customer and investigate service concerns"

    else:
        return "Maintain service quality and monitor satisfaction"


retention_priority["Recommended Action"] = (
    retention_priority["Retention Priority"]
    .apply(recommend_action)
)

# Sort customers by churn probability

retention_priority = retention_priority.sort_values(
    by="Churn Probability (%)",
    ascending=False
)

# Display priority metrics

urgent_customers = (
    retention_priority["Retention Priority"] == "URGENT"
).sum()

high_priority_customers = (
    retention_priority["Retention Priority"] == "HIGH"
).sum()

normal_customers = (
    retention_priority["Retention Priority"] == "NORMAL"
).sum()

st.subheader("Retention Priority Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Urgent Intervention",
        f"{urgent_customers:,}"
    )

with col2:
    st.metric(
        "High Priority",
        f"{high_priority_customers:,}"
    )

with col3:
    st.metric(
        "Normal Priority",
        f"{normal_customers:,}"
    )

# Display customers requiring attention

st.subheader("Customers Requiring Retention Attention")

priority_customers = retention_priority[
    retention_priority["Retention Priority"].isin(
        ["URGENT", "HIGH"]
    )
]

if not priority_customers.empty:

    st.dataframe(
        priority_customers.head(20),
        use_container_width=True,
        hide_index=True
    )

else:

    st.success(
        "No customers currently require urgent or high-priority intervention."
    )

st.caption(
    "Customers are ranked according to their predicted "
    "churn probability. Retention recommendations are "
    "based on assigned priority levels."
)

st.divider()
st.divider()

st.header("Customer Portfolio Risk Distribution")

st.write(
    "AI-powered assessment of customer churn risks "
    "across the entire customer portfolio."
)

# Prepare customer dataset

portfolio_data = df_dashboard.drop(
    columns=["customerID", "Churn"],
    errors="ignore"
).copy()

# Convert TotalCharges to numeric

portfolio_data["TotalCharges"] = pd.to_numeric(
    portfolio_data["TotalCharges"],
    errors="coerce"
).fillna(0)

# Categorical features

categorical_features = [
    "gender", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

# Encode categorical features

portfolio_encoded = pd.get_dummies(
    portfolio_data,
    columns=categorical_features
)

# Maintain exact model training feature order

portfolio_encoded = portfolio_encoded.reindex(
    columns=feature_names,
    fill_value=0
)

# Numerical features

numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

# Scale numerical features

portfolio_encoded[numeric_features] = scaler.transform(
    portfolio_encoded[numeric_features]
)

# Generate AI churn probabilities

portfolio_probabilities = model.predict_proba(
    portfolio_encoded
)[:, 1]

# Classify customer risk

# Prepare portfolio features

portfolio_encoded = df_dashboard.drop(
    columns=["Churn", "customerID"],
    errors="ignore"
)

portfolio_encoded = portfolio_encoded[numeric_features]

# Generate AI churn probabilities

# ==========================================
# CALCULATE PORTFOLIO PREDICTIONS
# ==========================================

portfolio_data = df_dashboard.copy()

portfolio_data = portfolio_data.drop(
    columns=[
        "customerID",
        "Churn",
        "Monthly Charges Group",
        "Senior Citizen Group"
    ],
    errors="ignore"
)

if "TotalCharges" in portfolio_data.columns:
    portfolio_data["TotalCharges"] = pd.to_numeric(
        portfolio_data["TotalCharges"], errors="coerce"
    ).fillna(0)

# 1. Encode text columns into 0/1 columns
portfolio_encoded = pd.get_dummies(portfolio_data)

# 2. Keep exactly the columns the model was trained on, in the same order
portfolio_encoded = portfolio_encoded.reindex(
    columns=model.feature_names_in_,
    fill_value=0
).astype(float)

# 3. Scale only the columns the scaler was trained on
scaler_columns = list(scaler.feature_names_in_)

portfolio_encoded[scaler_columns] = scaler.transform(
    portfolio_encoded[scaler_columns]
)

# 4. Predict
portfolio_probabilities = model.predict_proba(portfolio_encoded)[:, 1]
bins=[-0.001, 0.30, 0.60, 1.001],
labels=["Low Risk", "Medium Risk", "High Risk"]


# Risk distribution

risk_counts = (
    portfolio_results["Risk Category"]
    .value_counts()
    .reindex(
        ["Low Risk", "Medium Risk", "High Risk"],
        fill_value=0
    )
)

# Display risk metrics

st.subheader("Customer Risk Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Customers Assessed",
        f"{len(portfolio_results):,}"
    )

with col2:
    st.metric(
        "Low Risk",
        f"{risk_counts['Low Risk']:,}"
    )

with col3:
    st.metric(
        "Medium Risk",
        f"{risk_counts['Medium Risk']:,}"
    )

with col4:
    st.metric(
        "High Risk",
        f"{risk_counts['High Risk']:,}"
    )

# Risk distribution chart

st.subheader("AI Customer Risk Distribution")

risk_chart = pd.DataFrame({
    "Risk Category": risk_counts.index,
    "Number of Customers": risk_counts.values
})

st.bar_chart(
    risk_chart.set_index("Risk Category")
)

# Risk distribution percentages

st.subheader("Risk Distribution Percentages")

risk_percentages = (
    risk_counts / len(portfolio_results)
) * 100

for category, percentage in risk_percentages.items():

    st.write(
        f"{category}: {percentage:.2f}%"
    )

# Detailed customer risk table

st.subheader("Customer Portfolio Risk Assessment")

portfolio_results.insert(
    0,
    "Customer ID",
    df_dashboard["customerID"].values
)

st.dataframe(
    portfolio_results.sort_values(
        by="Churn Probability (%)",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Customer risk categories are based on predicted "
    "churn probabilities from the trained machine-learning model."
)

st.divider()
st.subheader("Personal Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Has Partner?", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

    with col2:
        tenure = st.number_input(
            "Customer Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

        phone_service = st.selectbox("Phone Service", ["Yes", "No"])

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

    st.divider()

    st.subheader("Internet and Support Services")

    col3, col4 = st.columns(2)

    with col3:
        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

    with col4:
        tech_support = st.selectbox(
            "Technical Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.subheader("Billing and Payment Information")

    col5, col6 = st.columns(2)

    with col5:
        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col6:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=150.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0
        )

    st.divider()

    submit_button = st.form_submit_button(
        "Analyze Customer Churn Risk",
        use_container_width=True
    )  


st.divider()

submit_button = st.button(
    "Analyze Customer Churn Risk",
    use_container_width=True
)
# Customer Churn Prediction

if submit_button:

    customer_data = {
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }

    # Create a customer feature row
    customer_df = pd.DataFrame([customer_data])

    # Prepare features in the exact training order
    encoded_customer = pd.DataFrame(
        0,
        index=[0],
        columns=feature_names
    )

    categorical_features = [
        'gender', 'Partner', 'Dependents', 'PhoneService',
        'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport',
        'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod'
    ]

    for column in categorical_features:
        dummy_name = f"{column}_{customer_data[column]}"

        if dummy_name in encoded_customer.columns:
            encoded_customer.loc[0, dummy_name] = 1

    # Add numerical features
    numeric_features = [
        'SeniorCitizen', 'tenure',
        'MonthlyCharges', 'TotalCharges'
    ]

    for column in numeric_features:
        encoded_customer.loc[0, column] = customer_data[column]

    # Scale numerical features
    encoded_customer[numeric_features] = scaler.transform(
        encoded_customer[numeric_features]
    )

    # Generate churn prediction
    churn_probability = model.predict_proba(
        encoded_customer
    )[0][1]

    prediction = int(churn_probability >= threshold)

      # Professional Customer Churn Dashboard

    st.divider()
    st.header("Customer Churn Intelligence Dashboard")

    st.metric(
        "Customer Churn Probability",
        f"{churn_probability * 100:.2f}%"
    )

    # Customer Risk Classification

    if churn_probability < 0.30:

        st.success("LOW RISK")

        st.write(
            "This customer has a relatively low likelihood of leaving."
        )

        st.info(
            "Recommendation: Maintain service quality and offer loyalty rewards."
        )

    elif churn_probability < 0.60:

        st.warning("MEDIUM RISK")

        st.write(
            "This customer shows signs of possible churn."
        )

        st.info(
            "Recommendation: Contact the customer and review their service experience."
        )

    else:

        st.error("HIGH RISK")

        st.write(
            "This customer has a high likelihood of leaving."
        )

        st.info(
            "Recommendation: Prioritise customer retention with personalised support."
        )

    # Churn Risk Indicator

    st.subheader("Churn Risk Indicator")
    st.progress(float(churn_probability))

    st.caption(
        f"Estimated churn probability: {churn_probability * 100:.2f}%"
    )

    # Business Retention Strategy

    st.divider()
    st.header("Business Retention Strategy")

    st.write(
        "Recommended actions to help the business reduce customer churn."
    )

    if churn_probability < 0.30:

        st.success("Retention Strategy: Customer Loyalty")

        st.write("""
        - Maintain excellent customer service.
        - Offer loyalty rewards.
        - Monitor customer satisfaction.
        """)

    elif churn_probability < 0.60:

        st.warning("Retention Strategy: Customer Engagement")

        st.write("""
        - Contact the customer to understand their needs.
        - Review their current subscription.
        - Offer suitable service improvements.
        - Monitor their satisfaction regularly.
        """)

    else:

        st.error("Retention Strategy: Urgent Intervention")

        st.write("""
        - Contact the customer as soon as possible.
        - Investigate possible service complaints.
        - Consider personalised discounts.
        - Offer a suitable retention package.
        - Arrange follow-up communication.
        """) 
    