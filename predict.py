"""
FastAPI application for Telco Customer Churn Prediction.
"""

from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import categorical_features


# Load the trained pipeline
MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "churn_prediction_pipeline.joblib"
pipeline = joblib.load(MODEL_PATH)

INPUT_COLUMNS = pipeline.feature_names_in_.tolist()

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="API for predicting customer churn.",
    version="1.0.0"
)


class CustomerData(BaseModel):
    """
    Defines the expected customer input features.
    """

    gender: str
    seniorcitizen: int = Field(ge=0, le=1)
    partner: str
    dependents: str
    tenure: int = Field(ge=0)
    phoneservice: str
    multiplelines: str
    internetservice: str
    onlinesecurity: str
    onlinebackup: str
    deviceprotection: str
    techsupport: str
    streamingtv: str
    streamingmovies: str
    contract: str
    paperlessbilling: str
    paymentmethod: str
    monthlycharges: float = Field(ge=0)
    totalcharges: float = Field(ge=0)


@app.get("/ping")
def ping():
    return {"status": "ok", "message": "Churn prediction API is running"}


@app.post("/predict")
def predict_churn(customer: CustomerData) -> dict:
    """
    Predicts the probability of customer churn.
    Returns: dict: Predicted churn probability and classification.
    """

    customer_data = customer.model_dump()

    # Normalize categorical values as done during training
    for column in categorical_features:
        if isinstance(customer_data[column], str):
            customer_data[column] = customer_data[column].strip().lower().replace(" ", "_")

    customer_df = pd.DataFrame([customer_data], columns=INPUT_COLUMNS)

    churn_probability = float(pipeline.predict_proba(customer_df)[0, 1])
    prediction = int(pipeline.predict(customer_df)[0])

    return {
        "churn_probability": round(churn_probability, 4),
        "prediction": prediction,
        "churn_label": "Will Churn" if prediction == 1 else "Will Not Churn"
    }