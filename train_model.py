"""Only needed if you don't have churn_model.joblib (it is normally created by the notebook).
Run:  python train_model.py   -> creates churn_model.joblib with the same structure as the notebook."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn_features import add_features

SEED = 42
df = pd.read_csv("telco_customer_churn.csv")

# --- same cleaning as the notebook ---
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop_duplicates(subset="customerID", keep="first").reset_index(drop=True)
df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0
df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].median())
df["PaymentMethod"] = df["PaymentMethod"].fillna(df["PaymentMethod"].mode()[0])
df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df = df.drop(columns="customerID")

X, y = df.drop(columns="Churn"), df["Churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

fe = add_features(X_tr)
num = fe.select_dtypes(include="number").columns.tolist()
cat = fe.select_dtypes(exclude="number").columns.tolist()

prep = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat),
])
model = Pipeline([("prep", prep), ("model", RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_leaf=4, class_weight="balanced",
    random_state=SEED, n_jobs=-1))])
pipe = Pipeline([("features", FunctionTransformer(add_features)), ("model", model)])

# threshold = best F1 on out-of-fold train predictions
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
ths = np.arange(0.1, 0.9, 0.01)
thr = float(ths[int(np.argmax([f1_score(y_tr, oof >= t) for t in ths]))])

pipe.fit(X_tr, y_tr)
p = pipe.predict_proba(X_te)[:, 1]
print(f"Test AUC={roc_auc_score(y_te, p):.3f}  F1={f1_score(y_te, p >= thr):.3f}  threshold={thr:.2f}")

joblib.dump({
    "pipeline": pipe,
    "threshold": thr,
    "model_name": "Random Forest",
    "raw_columns": X.columns.tolist(),
    "categories": {c: sorted(df[c].unique().tolist()) for c in df.select_dtypes("object").columns},
}, "churn_model.joblib")
print("Saved churn_model.joblib")
