import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import churn_features  # noqa: F401  (the saved pipeline imports add_features from here)

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="centered")

HERE = Path(__file__).parent
MODEL_PATH = HERE / "churn_model.joblib"


@st.cache_resource(show_spinner="Training the model (first start only, about a minute)...")
def load_artifact():
    if not MODEL_PATH.exists():
        subprocess.run([sys.executable, "train_model.py"], cwd=HERE, check=True)
    return joblib.load(MODEL_PATH)


try:
    art = load_artifact()
except Exception as e:
    st.error(f"Could not load or train the model: {e}")
    st.stop()

pipeline = art["pipeline"]
threshold = art["threshold"]
raw_columns = art["raw_columns"]
cats = art["categories"]

st.title("📉 Customer Churn Predictor")
st.caption(f"Model: {art.get('model_name', 'unknown')} · decision threshold: {threshold:.2f}")


def select(label, col, default=None):
    options = cats[col]
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, key=col)


with st.form("customer"):
    st.subheader("Profile")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gender = select("Gender", "gender")
    with c2:
        senior = select("Senior citizen", "SeniorCitizen", "No")
    with c3:
        partner = select("Partner", "Partner", "No")
    with c4:
        dependents = select("Dependents", "Dependents", "No")

    st.subheader("Services")
    c1, c2, c3 = st.columns(3)
    with c1:
        phone = select("Phone service", "PhoneService", "Yes")
        multiple = select("Multiple lines", "MultipleLines")
        internet = select("Internet service", "InternetService", "Fiber optic")
    with c2:
        security = select("Online security", "OnlineSecurity", "No")
        backup = select("Online backup", "OnlineBackup", "No")
        protection = select("Device protection", "DeviceProtection", "No")
    with c3:
        support = select("Tech support", "TechSupport", "No")
        tv = select("Streaming TV", "StreamingTV", "No")
        movies = select("Streaming movies", "StreamingMovies", "No")

    st.subheader("Account")
    c1, c2 = st.columns(2)
    with c1:
        contract = select("Contract", "Contract", "Month-to-month")
        paperless = select("Paperless billing", "PaperlessBilling", "Yes")
        payment = select("Payment method", "PaymentMethod")
    with c2:
        tenure = st.number_input("Tenure (months)", 0, 72, 3)
        monthly = st.number_input("Monthly charges", 0.0, 200.0, 95.0, step=0.5)
        total = st.number_input("Total charges (0 = auto: tenure × monthly)", 0.0, 10000.0, 0.0, step=10.0)

    submitted = st.form_submit_button("Predict churn", type="primary")
if submitted:
    if total == 0:
        total = float(tenure * monthly)

    row = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection,
        "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }
    X = pd.DataFrame([row])[raw_columns]  # same column order as training
    proba = float(pipeline.predict_proba(X)[0, 1])
    churn = proba >= threshold

    st.divider()
    st.metric("Churn probability", f"{proba:.1%}")
    st.progress(min(max(proba, 0.0), 1.0))
    if churn:
        st.error(f"⚠️ Likely to CHURN (probability {proba:.1%} ≥ threshold {threshold:.0%})")
        st.write("Suggested action: offer a retention deal, e.g. a longer contract or a free security/support add-on.")
    else:
        st.success(f"✅ Likely to STAY (probability {proba:.1%} < threshold {threshold:.0%})")
