import joblib
import pandas as pd
import streamlit as st
from features import add_features

bundle = joblib.load("churn_model.joblib")
data = pd.read_csv("data/telco.csv")

st.title("Customer Churn Prediction")
st.write("Enter a customer's details to estimate the risk of them leaving.")

row = {}
for col in data.columns.drop(["customerID", "TotalCharges", "Churn"]):
    if col == "tenure":
        row[col] = st.number_input("Months as a customer", 0, 72, 12)
    elif col == "MonthlyCharges":
        row[col] = st.number_input("Monthly charges", 18.0, 120.0, 70.0)
    else:
        row[col] = st.selectbox(col, sorted(data[col].unique().tolist()))
row["TotalCharges"] = st.number_input(
    "Total charges so far", 0.0, 10000.0, float(row["tenure"] * row["MonthlyCharges"]))

if st.button("Predict"):
    X = add_features(pd.DataFrame([row]))
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X)[0, 1]
        st.metric("Estimated churn chance", f"{score:.0%}")
    else:  # SVM gives a score, not a percentage
        score = model.decision_function(X)[0]
    if score >= bundle["cutoff"]:
        st.warning("High risk of leaving")
    else:
        st.success("Low risk of leaving")
    st.caption("The app does not check for impossible combinations, "
               "for example no internet but online security.")
