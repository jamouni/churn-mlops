import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import MODEL_DIR

# Load model artifacts
model_path = os.path.join(MODEL_DIR, "best_model.pkl")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
columns_path = os.path.join(MODEL_DIR, "columns.pkl")

if not os.path.exists(model_path):
    raise FileNotFoundError("best_model.pkl not found in models/. Run training first.")
if not os.path.exists(scaler_path):
    raise FileNotFoundError("scaler.pkl not found in models/. Run preprocessing first.")
if not os.path.exists(columns_path):
    raise FileNotFoundError("columns.pkl not found in models/. Run preprocessing first.")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)
feature_columns = joblib.load(columns_path)

app = FastAPI(title="Telco Churn Predictor API", version="1.0.0")


class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


def preprocess_input(data: dict):
    df = pd.DataFrame([data])

    # Clean numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # Map binary columns
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    # Gender mapping
    if "gender" in df.columns:
        df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

    # One-hot encoding
    df = pd.get_dummies(
        df,
        columns=[
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaymentMethod",
        ],
    )

    # Align with training columns
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_columns]

    # Scale numeric columns
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df[numeric_cols] = scaler.transform(df[numeric_cols])

    return df


@app.get("/")
def root():
    return {"message": "Telco Churn Predictor API is live"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: CustomerData):
    try:
        input_df = preprocess_input(data.model_dump())
        prediction = model.predict(input_df)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_df)[0][1]
        else:
            probability = None

        return {
            "prediction": int(prediction),
            "prediction_label": "Churn" if int(prediction) == 1 else "No Churn",
            "churn_probability": round(float(probability), 4) if probability is not None else None,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))