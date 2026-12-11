"""
Separates the data into train, validation and test sets by 60/20/20 split
Prepares both the feature matrix and target variable by separating target column from feature matrix
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from src.data_cleaning import process_clean_data

def load_data() -> pd.DataFrame:
    "Loads the cleaned data"
    return process_clean_data()

def train_val_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    "Splits the data in two ways. First 80, 20 then we split the 80 split into 60 20"

    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state = 1)
    df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=1)

    # Fixing random indexes 
    df_full_train = df_full_train.reset_index(drop=True)
    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    assert len(df_train) + len(df_val) + len(df_test) == len(df)

    return df_full_train, df_train, df_val, df_test

def target_variable(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    "Extracts the target variable from the feature matrix. The target variable is churn column"

    y_train = df_train["churn"].to_numpy()
    y_val = df_val["churn"].to_numpy()
    y_test = df_test["churn"].to_numpy()

    assert len(y_train) == len(df_train)
    assert len(y_val) == len(df_val)
    assert len(y_test) == len(df_test)

    return y_train, y_val, y_test

def feature_matrix(df_full_train: pd.DataFrame, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    "Deletes the target variable from the feature matrix"

    X_full_train = df_full_train.drop(columns=["churn"])
    X_train = df_train.drop(columns = ["churn"])
    X_val = df_val.drop(columns = ["churn"])
    X_test = df_test.drop(columns = ["churn"])

    target_col = "churn"
    for X in [X_train, X_val, X_test]:
        assert target_col not in X.columns


    return X_full_train, X_train, X_val, X_test

def process_train_val_test_split(
    df: pd.DataFrame | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    "Centralizes separation of data into train validation, test sets"
    if df is None:
        df = load_data()
    df = df.copy()
    df_full_train, df_train, df_val, df_test = train_val_test_split(df)
    y_train, y_val, y_test = target_variable(df_train, df_val, df_test)
    X_full_train, X_train, X_val, X_test = feature_matrix(df_full_train, df_train, df_val, df_test)

    return df_full_train, X_full_train, X_train, X_val, X_test, y_train, y_val, y_test

