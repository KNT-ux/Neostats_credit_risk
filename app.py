import streamlit as st
import pandas as pd
import numpy as np
import joblib

# IMPORTANT: MUST be first Streamlit command
st.set_page_config(page_title="Credit Risk AI Platform", layout="wide")

# Load saved artifacts
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")

st.title("💳 AI Credit Risk Prediction System")
st.write("Enter applicant details to predict loan default risk")

# ------------------------
# INPUT FORM
# ------------------------
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["M", "F"])
    income = st.number_input("Income", min_value=0)
    age = st.number_input("Age", min_value=18, max_value=100)

with col2:
    loan_amount = st.number_input("Loan Amount", min_value=0)
    credit_history = st.selectbox("Credit History", ["Good", "Bad"])

# ------------------------
# PREPROCESS INPUT
# ------------------------
def preprocess():
    data = pd.DataFrame([{
        "CODE_GENDER": gender,
        "AMT_INCOME_TOTAL": income,
        "AGE": age,
        "AMT_CREDIT": loan_amount,
        "CREDIT_HISTORY": credit_history
    }])

    # Encode categorical
    for col in encoders:
        if col in data.columns:
            data[col] = encoders[col].transform(data[col])

    return scaler.transform(data)

# ------------------------
# PREDICT
# ------------------------
if st.button("Predict Risk"):
    input_data = preprocess()
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    st.subheader("Result")

    if prediction == 1:
        st.error(f"⚠ HIGH RISK: Default Probability = {prob:.2f}")
    else:
        st.success(f"LOW RISK: Default Probability = {prob:.2f}")