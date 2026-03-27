import os
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_DIR


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def preprocess_data(df: pd.DataFrame):
    df = df.copy()

    # Drop identifier column if exists
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    # Handle missing values
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Binary mapping
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    # Gender mapping
    if "gender" in df.columns:
        df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

    # One-hot encode categorical columns
    categorical_cols = [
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
    ]

    existing_categorical_cols = [col for col in categorical_cols if col in df.columns]
    df = pd.get_dummies(df, columns=existing_categorical_cols)

    # Scale numerical features only once
    scaled_columns = ["tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    df[scaled_columns] = scaler.fit_transform(df[scaled_columns])

    # Save scaler and feature columns
    os.makedirs(MODEL_DIR, exist_ok=True)
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, "columns.pkl"))

    return X, y, df


def save_processed_data(df: pd.DataFrame, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")