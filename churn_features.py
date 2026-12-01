import numpy as np
import pandas as pd

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features from the raw (cleaned) churn columns."""
    df = df.copy()
    # Average amount actually paid per month over the customer's life
    df["AvgChargesPerMonth"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1), df["MonthlyCharges"])
    # Recent price change vs historical average (price increase can trigger churn)
    df["ChargeDelta"] = df["MonthlyCharges"] - df["AvgChargesPerMonth"]
    # Number of subscribed add-on services (engagement / switching cost)
    df["NumAddOns"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    # Tenure bands
    df["TenureGroup"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72], labels=["0-1y", "1-2y", "2-4y", "4-6y"]).astype(str)
    # Flags
    df["IsNewCustomer"] = (df["tenure"] <= 6).astype(int)
    df["AutoPayment"] = df["PaymentMethod"].str.contains("automatic", na=False).astype(int)
    df["HasFamily"] = ((df["Partner"] == "Yes") | (df["Dependents"] == "Yes")).astype(int)
    df["NoProtection"] = ((df["InternetService"] != "No") & (df["OnlineSecurity"] == "No") & (df["TechSupport"] == "No")).astype(int)
    return df
