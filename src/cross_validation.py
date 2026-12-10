"""
Cross-validation module.

Evaluates model performance using stratified k-fold cross-validation.
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from src.model_training import build_model


def cross_validate_model(X: pd.DataFrame, y: np.ndarray, C: float = 1.0, n_splits: int = 5) -> np.ndarray:
    """
    Evaluates a Logistic Regression model using stratified cross-validation.
    """

    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)
    scores = []

    for train_idx, val_idx in kfold.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = build_model(C=C)
        model.fit(X_train, y_train)

        y_pred = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_pred)

        scores.append(auc)

    return np.array(scores)