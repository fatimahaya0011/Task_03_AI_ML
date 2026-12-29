"""Shared cleaning and feature steps, used by both training and the app.
One copy means the app treats new data exactly like the training data."""
import pandas as pd

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(df):
    df = df.copy()
    # Blank TotalCharges only happens for brand new customers (tenure 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0
    # Customers using more services may find it harder to leave.
    df["num_services"] = (df[SERVICES] == "Yes").sum(axis=1) + (df["InternetService"] != "No")
    # Average bill over the whole stay. clip avoids dividing by zero.
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    return df
