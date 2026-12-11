"""FastAPI application for Telco Customer Churn decision support."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.config import categorical_features
from src.model_persistence import load_model_metrics


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "churn_prediction_pipeline.joblib"
METRICS_PATH = BASE_DIR / "artifacts" / "model_metrics.json"
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"


def load_serving_assets() -> tuple[Any, list[str], dict]:
    """Load the trusted fitted pipeline and metrics tied to its exact bytes."""
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model artifact not found: {MODEL_PATH}")
    try:
        model = joblib.load(MODEL_PATH)
        columns = model.feature_names_in_.tolist()
        metrics = load_model_metrics(METRICS_PATH, MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Unable to load model serving assets: {exc}") from exc
    expected = set(categorical_features) | {
        "tenure", "monthlycharges", "totalcharges"
    }
    if set(columns) != expected:
        raise RuntimeError("Model artifact feature columns do not match the API schema")
    return model, columns, metrics


pipeline, INPUT_COLUMNS, model_metrics = load_serving_assets()
DECISION_THRESHOLD = float(model_metrics["decision_threshold"])

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Churn propensity and human-reviewed retention decision support.",
    version="1.2.0",
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class CustomerData(BaseModel):
    """The 19 customer features expected by the trained pipeline."""

    model_config = ConfigDict(extra="forbid")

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
    monthlycharges: float = Field(ge=0, allow_inf_nan=False)
    totalcharges: float = Field(ge=0, allow_inf_nan=False)


def infer_customer(customer: CustomerData) -> dict[str, Any]:
    """Run the shared inference and retention decision logic."""
    customer_data = customer.model_dump()
    for column in categorical_features:
        if isinstance(customer_data[column], str):
            customer_data[column] = (
                customer_data[column].strip().lower().replace(" ", "_")
            )

    customer_df = pd.DataFrame([customer_data], columns=INPUT_COLUMNS)
    probability = float(pipeline.predict_proba(customer_df)[0, 1])
    prediction = int(probability >= DECISION_THRESHOLD)
    if prediction:
        recommendation = {
            "headline": "Retention outreach recommended",
            "suggested_actions": [
                "Prioritize the customer for retention follow-up.",
                "Review their service experience.",
                "Consider a personalized promotional offer.",
                "Recommend a targeted retention email or SMS.",
                "Consider a suitable contract or subscription incentive.",
            ],
        }
    else:
        recommendation = {
            "headline": "Customer retention outlook is favourable",
            "suggested_actions": [
                "Continue standard customer engagement.",
                "Maintain service quality.",
                "Monitor customer activity periodically.",
            ],
        }

    return {
        "churn_probability": round(probability, 4),
        "prediction": prediction,
        "churn_label": "Will Churn" if prediction else "Will Not Churn",
        "risk_classification": "High" if prediction else "Low",
        "recommended_retention_action": recommendation["headline"],
        "suggested_actions": recommendation["suggested_actions"],
        "decision_threshold": DECISION_THRESHOLD,
        "marketing_notice": (
            "This is decision support only. Review recommendations and confirm "
            "appropriate marketing consent before any outreach. Churn propensity "
            "does not predict response to an offer."
        ),
    }


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    if not TEMPLATE_PATH.is_file():
        raise HTTPException(status_code=500, detail="Dashboard template is unavailable")
    return FileResponse(TEMPLATE_PATH)


@app.get("/ping")
def ping() -> dict[str, str]:
    return {"status": "ok", "message": "Churn prediction API is running"}


@app.get("/model-info")
def get_model_info() -> dict[str, Any]:
    """Return held-out performance for the exact model currently being served."""
    return model_metrics


@app.post("/predict")
def predict_churn(customer: CustomerData) -> dict[str, Any]:
    """Return churn propensity and human-reviewed retention guidance."""
    try:
        return infer_customer(customer)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid customer data: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
