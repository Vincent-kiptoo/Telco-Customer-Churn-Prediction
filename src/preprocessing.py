"""
This module builds a preprocessing pipeline that:
1. Standardizes numerical features using StandardScaler.
2. Encodes categorical features using OneHotEncoder.
3. Combines both transformations using ColumnTransformer.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import categorical_features, numerical_features

def build_preprocessor() -> ColumnTransformer:
    preprocessor = ColumnTransformer(
        transformers =[
            ("numerical", StandardScaler(), numerical_features),
            ("categorical", OneHotEncoder(handle_unknown = "ignore"), categorical_features)
        ]
    )

    return preprocessor