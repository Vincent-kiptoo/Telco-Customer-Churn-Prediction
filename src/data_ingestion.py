"""
This module is responsible for bringing raw data into 
the project and making it available for downstream processing.
"""

import pandas as pd

from src.config import data_url


def download_data_from_github_repo(url: str = data_url) -> pd.DataFrame:
    """Download the configured dataset (or another CSV) into a DataFrame."""
    return pd.read_csv(url)
