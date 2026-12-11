"""
Model training module.

Builds and trains a Logistic Regression classification pipeline.
"""

import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.preprocessing import build_preprocessor


def build_model(C: float = 1.0) -> Pipeline:
    """
    Builds an unfitted Logistic Regression pipeline.
    """

    model = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(alpha=1 / C, max_iter=1000))
    ])

    return model


def train_model(X_train: pd.DataFrame, y_train: np.ndarray, C: float = 1.0) -> Pipeline:
    """
    Fits a Logistic Regression pipeline using training data.
    """

    model = build_model(C=C)
    model.fit(X_train, y_train)

    return model
