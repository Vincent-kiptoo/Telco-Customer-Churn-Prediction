"""Basic data cleaning for downstream analysis."""

import pandas as pd
from pandas.api.types import is_string_dtype

from src.data_ingestion import download_data_from_github_repo


def load_data() -> pd.DataFrame:
    """Load the configured dataset."""
    return download_data_from_github_repo()


def colum_consistencies(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and whitespace in categorical values."""
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    categorical_features = [
        column for column in df.columns if is_string_dtype(df[column].dtype)
    ]

    for cat_col in categorical_features:
        df[cat_col] = (
            df[cat_col]
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", "_", regex=True)
        )
    return df


def fix_totalcharges_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Convert TotalCharges to numeric, treating invalid/missing values as 0."""
    df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")
    df["totalcharges"] = df["totalcharges"].fillna(0)
    return df


def encode_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """Encode yes/no churn labels as integers 1/0."""
    labels = df["churn"].astype("string").str.strip().str.lower()
    encoded = labels.map({"yes": 1, "no": 0})
    if encoded.isna().any():
        unexpected = labels[encoded.isna()].unique().tolist()
        raise ValueError(f"Unexpected churn labels: {unexpected}")
    df["churn"] = encoded.astype(int)
    return df


def process_clean_data(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Clean a supplied DataFrame, or load the configured dataset if omitted."""
    if df is None:
        df = load_data()

    df = df.copy()
    df = colum_consistencies(df)
    df = fix_totalcharges_feature(df)
    df = encode_target_variable(df)
    df = df.drop(columns = ["customerid"])
    return df
