"""
Model persistence module.

Saves and loads trained machine learning pipelines.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import joblib

from sklearn.pipeline import Pipeline


def save_model(model: Pipeline, output_path: str) -> None:
    """
    Saves a fitted machine learning pipeline.
    """

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)


def load_model(model_path: str) -> Pipeline:
    """
    Loads a saved machine learning pipeline.
    """

    return joblib.load(model_path)


def model_sha256(model_path: str | Path) -> str:
    """Return the SHA-256 digest of a serialized model artifact."""
    digest = hashlib.sha256()
    with Path(model_path).open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model_metrics(
    metrics: dict,
    model_path: str | Path,
    sample_count: int,
    output_path: str | Path = "artifacts/model_metrics.json",
    threshold: float = 0.5,
    model_version: str = "1.2",
) -> None:
    """Persist held-out evaluation metrics and bind them to a model digest."""
    required = ("accuracy", "precision", "recall", "f1_score", "roc_auc")
    missing = [name for name in required if name not in metrics]
    if missing:
        raise ValueError(f"Missing evaluation metrics: {', '.join(missing)}")
    if sample_count <= 0:
        raise ValueError("Evaluation sample_count must be positive")
    if not 0 < threshold < 1:
        raise ValueError("Decision threshold must be between 0 and 1")

    payload = {
        "model_version": model_version,
        "model_sha256": model_sha256(model_path),
        "evaluation": {
            name: float(metrics[name]) for name in required
        },
        "evaluation_sample_count": int(sample_count),
        "decision_threshold": float(threshold),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": "held_out_test",
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_model_metrics(
    metrics_path: str | Path,
    model_path: str | Path,
) -> dict:
    """Load and validate metrics, rejecting files for a different model."""
    path = Path(metrics_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model metrics file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Could not read model metrics: {exc}") from exc

    required = {
        "model_version", "model_sha256", "evaluation",
        "evaluation_sample_count", "decision_threshold", "evaluated_at",
        "evaluation_split",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Model metrics file is missing required metadata")
    values = payload["evaluation"]
    metric_names = {"accuracy", "precision", "recall", "f1_score", "roc_auc"}
    if not isinstance(values, dict) or not metric_names.issubset(values):
        raise ValueError("Model metrics file is missing evaluation metrics")
    try:
        numeric = [float(values[name]) for name in metric_names]
        sample_count = int(payload["evaluation_sample_count"])
        threshold = float(payload["decision_threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Model metrics contain invalid numeric values") from exc
    if any(not 0 <= value <= 1 for value in numeric):
        raise ValueError("Evaluation metrics must be between 0 and 1")
    if sample_count <= 0 or not 0 < threshold < 1:
        raise ValueError("Invalid evaluation sample count or decision threshold")
    if payload["evaluation_split"] != "held_out_test":
        raise ValueError("Metrics must come from the held-out test split")
    if payload["model_sha256"] != model_sha256(model_path):
        raise ValueError("Model metrics do not match the loaded model artifact")
    return payload
