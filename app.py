import streamlit as st
import joblib
import json
from pp import preprocess_input

st.title("Attrition - Demo Streamlit App")

# load model and feature cols
model = joblib.load("model.pkl")
with open("feature_columns.json") as f:
    feature_cols = json.load(f)

# basic inputs (expand this as needed)
st.sidebar.header("Employee inputs")
Age = st.sidebar.number_input("Age", 18, 65, 30)
MonthlyIncome = st.sidebar.number_input("MonthlyIncome", 1000, 50000, 5000)
OverTime = st.sidebar.selectbox("OverTime", ["No","Yes"])
JobSatisfaction = st.sidebar.slider("JobSatisfaction (1-5)", 1, 5, 3)
BusinessTravel = st.sidebar.selectbox("BusinessTravel", ["Non-Travel","Travel_Rarely","Travel_Frequently"])
JobRole = st.sidebar.selectbox("JobRole", ["Sales Executive","Research Scientist","Manager","Human Resources","Laboratory Technician","Manufacturing Director","Research Director","Sales Representative"])
MaritalStatus = st.sidebar.selectbox("MaritalStatus", ["Single","Married"])

input_dict = {
    "Age": Age,
    "MonthlyIncome": MonthlyIncome,
    "OverTime": OverTime,
    "JobSatisfaction": JobSatisfaction,
    "BusinessTravel": BusinessTravel,
    "JobRole": JobRole,
    "MaritalStatus": MaritalStatus
}

if st.button("Predict Attrition"):
    X = preprocess_input(input_dict)
    prob = model.predict_proba(X)[:,1][0]
    st.write(f"Attrition probability: {prob:.2%}")
