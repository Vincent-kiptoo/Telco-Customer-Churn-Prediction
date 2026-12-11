"""API and model-metadata tests for the decision-support dashboard."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import predict
from src.model_persistence import load_model_metrics, save_model_metrics


client = TestClient(predict.app)


@pytest.fixture
def customer_payload():
    return {
        "gender": "Female", "seniorcitizen": 0, "partner": "Yes",
        "dependents": "No", "tenure": 12, "phoneservice": "Yes",
        "multiplelines": "No", "internetservice": "DSL",
        "onlinesecurity": "Yes", "onlinebackup": "No",
        "deviceprotection": "No", "techsupport": "No",
        "streamingtv": "No", "streamingmovies": "No",
        "contract": "Month-to-month", "paperlessbilling": "Yes",
        "paymentmethod": "Electronic check", "monthlycharges": 55.5,
        "totalcharges": 666.0,
    }


def test_homepage_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "Customer churn dashboard" in response.text


def test_ping():
    response = client.get("/ping")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info_contains_held_out_metrics():
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["evaluation_sample_count"] > 0
    assert body["evaluation_split"] == "held_out_test"
    assert set(body["evaluation"]) == {
        "accuracy", "precision", "recall", "f1_score", "roc_auc"
    }


def test_successful_prediction_preserves_original_fields(customer_payload):
    response = client.post("/predict", json=customer_payload)
    assert response.status_code == 200
    body = response.json()
    assert {"churn_probability", "prediction", "churn_label"} <= body.keys()
    assert {"risk_classification", "recommended_retention_action",
            "suggested_actions", "decision_threshold"} <= body.keys()
    assert 0 <= body["churn_probability"] <= 1


def test_missing_fields_are_rejected(customer_payload):
    del customer_payload["gender"]
    response = client.post("/predict", json=customer_payload)
    assert response.status_code == 422


@pytest.mark.parametrize("field,value", [("tenure", -1), ("monthlycharges", -1)])
def test_invalid_numerical_values_are_rejected(customer_payload, field, value):
    customer_payload[field] = value
    response = client.post("/predict", json=customer_payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "probability,prediction,headline,action_count",
    [
        (0.8, 1, "Retention outreach recommended", 5),
        (0.2, 0, "Customer retention outlook is favourable", 3),
    ],
)
def test_retention_recommendations(
    monkeypatch, customer_payload, probability, prediction, headline, action_count
):
    class StubModel:
        def predict_proba(self, frame):
            return np.array([[1 - probability, probability]])

    monkeypatch.setattr(predict, "pipeline", StubModel())
    response = client.post("/predict", json=customer_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == prediction
    assert body["recommended_retention_action"] == headline
    assert len(body["suggested_actions"]) == action_count


def test_metrics_round_trip_and_model_binding(tmp_path):
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"trusted test artifact")
    metrics_path = tmp_path / "model_metrics.json"
    values = {
        "accuracy": 0.8, "precision": 0.7, "recall": 0.6,
        "f1_score": 0.65, "roc_auc": 0.85,
    }
    save_model_metrics(values, model_path, 17, metrics_path)
    loaded = load_model_metrics(metrics_path, model_path)
    assert loaded["evaluation"] == values
    model_path.write_bytes(b"different artifact")
    with pytest.raises(ValueError, match="do not match"):
        load_model_metrics(metrics_path, model_path)


def test_invalid_metrics_are_rejected(tmp_path):
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"artifact")
    metrics_path = tmp_path / "model_metrics.json"
    metrics_path.write_text(json.dumps({"evaluation": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required metadata"):
        load_model_metrics(metrics_path, model_path)
