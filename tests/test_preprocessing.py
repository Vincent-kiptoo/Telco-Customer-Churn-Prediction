import numpy as np
import pandas as pd

from src.config import categorical_features, numerical_features
from src.preprocessing import build_preprocessor


def _sample_features():
    rows = 3
    data = {feature: [1.0, 2.0, 3.0] for feature in numerical_features}
    data.update({feature: ["yes", "no", "yes"] for feature in categorical_features})
    data["contract"] = ["month_to_month", "one_year", "two_year"]
    return pd.DataFrame(data)


def test_preprocessor_scales_numeric_and_encodes_categorical_features():
    features = _sample_features()
    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(features)

    assert transformed.shape[0] == len(features)
    # The numerical columns are standardized to zero mean.
    numeric_output = transformed[:, : len(numerical_features)]
    np.testing.assert_allclose(np.asarray(numeric_output.mean(axis=0)).ravel(), 0.0)
    # One-hot columns follow the three configured numerical columns.
    assert transformed.shape[1] > len(numerical_features)


def test_preprocessor_ignores_unseen_categories_after_fitting():
    training = _sample_features()
    preprocessor = build_preprocessor().fit(training)
    unseen = training.iloc[[0]].copy()
    unseen["contract"] = "new_contract"

    transformed = preprocessor.transform(unseen)

    assert transformed.shape[0] == 1
    assert transformed.shape[1] == preprocessor.transform(training).shape[1]
