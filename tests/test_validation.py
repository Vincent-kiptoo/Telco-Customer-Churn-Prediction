import pandas as pd

from src.validation import process_train_val_test_split


def test_process_split_returns_expected_sizes_features_and_targets():
    data = pd.DataFrame(
        {
            "customer": range(20),
            "feature": [f"group_{i % 3}" for i in range(20)],
            "churn": [i % 2 for i in range(20)],
        }
    )

    full_train, X_full_train, X_train, X_val, X_test, y_train, y_val, y_test = (
        process_train_val_test_split(data)
    )

    assert len(full_train) == len(X_full_train) == 16
    assert len(X_train) == len(y_train) == 12
    assert len(X_val) == len(y_val) == 4
    assert len(X_test) == len(y_test) == 4
    assert "churn" not in X_full_train.columns
    assert all("churn" not in frame.columns for frame in (X_train, X_val, X_test))
    assert set(X_full_train["customer"]) == set(X_train["customer"]) | set(
        X_val["customer"]
    )
    assert not (set(X_full_train["customer"]) & set(X_test["customer"]))
    assert set(y_train) == set(y_val) == set(y_test) == {0, 1}

