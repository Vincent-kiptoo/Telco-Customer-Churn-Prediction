import pandas as pd
import pytest

from src.data_cleaning import process_clean_data


def test_process_clean_data_normalizes_values_and_encodes_target():
    raw = pd.DataFrame(
        {
            "CustomerID": ["A1", "A2"],
            "TotalCharges": ["29.85", " "],
            "Contract Type": ["Month to month", "ONE YEAR"],
            "Churn": [" Yes ", "no"],
        }
    )

    cleaned = process_clean_data(raw)

    assert list(cleaned.columns) == ["totalcharges", "contract_type", "churn"]
    assert cleaned["contract_type"].tolist() == ["month_to_month", "one_year"]
    assert cleaned["totalcharges"].tolist() == [29.85, 0.0]
    assert cleaned["churn"].tolist() == [1, 0]
    # Cleaning works on a copy and leaves the caller's DataFrame intact.
    assert "CustomerID" in raw.columns


def test_process_clean_data_rejects_unknown_churn_label():
    raw = pd.DataFrame(
        {"customerID": ["A1"], "TotalCharges": ["10"], "Churn": ["maybe"]}
    )

    with pytest.raises(ValueError, match="Unexpected churn labels"):
        process_clean_data(raw)
