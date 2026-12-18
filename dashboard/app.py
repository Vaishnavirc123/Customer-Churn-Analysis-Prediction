
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# App title
st.title("Customer Churn Analysis & Prediction")
st.write("Predict whether a customer is likely to leave the service.")

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"

model = joblib.load(MODEL_PATH)

# Customer details
st.subheader("Enter Customer Details")

gender = st.selectbox("Gender", ["Male", "Female"])

senior = st.selectbox("Senior Citizen", [0, 1])

partner = st.selectbox("Partner", ["Yes", "No"])

dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.number_input(
    "Tenure (Months)", min_value=0, max_value=72, value=12
)

phone = st.selectbox("Phone Service", ["Yes", "No"])

multiple = st.selectbox(
    "Multiple Lines",
    ["Yes", "No", "No phone service"]
)

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

protection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

support = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox(
    "Paperless Billing", ["Yes", "No"]
)

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.number_input(
    "Monthly Charges", min_value=0.0, value=50.0
)

total = st.number_input(
    "Total Charges", min_value=0.0, value=600.0
)

# Prediction button
if st.button("Predict Churn"):

    # Create customer data
    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    # Make prediction

    # Calculate churn probability
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(customer)[0]
        classes = list(model.classes_)

        churn_index = next(
            (
                i for i, label in enumerate(classes)
                if str(label).strip().lower() in ["yes", "1", "true"]
            ),
            None
        )

        if churn_index is None:
            st.error("Could not identify the churn class in the model.")
        else:
            probability = probabilities[churn_index] * 100

            st.subheader("Prediction Result")

            st.metric(
                "Churn Probability",
                f"{probability:.2f}%"
            )

            if str(prediction).strip().lower() in ["yes", "1", "true"]:
                st.error("Customer is likely to churn!")
            else:
                st.success("Customer is likely to stay!")

    else:
        st.error("The loaded model does not support probability predictions.")
