"""
Model persistence module.

Saves and loads trained machine learning pipelines.
"""

from pathlib import Path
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