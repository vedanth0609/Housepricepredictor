"""Data preprocessing module for House Price Predictor."""

import pandas as pd
from pathlib import Path


def preprocess(filepath: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load and preprocess the house prices dataset.

    Args:
        filepath: Path to the CSV file containing the dataset.

    Returns:
        A tuple containing:
        - features_df: DataFrame with preprocessed features
        - target_series: Series containing SalePrice values
        - feature_column_names: List of feature column names
    """
    df = pd.read_csv(filepath)
    if "price" in df.columns: df = df.rename(columns={"price": "SalePrice"})

    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    null_ratios = df.isnull().mean()
    cols_to_drop = null_ratios[null_ratios > 0.4].index.tolist()
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
            df[col] = df[col].fillna(mode_val)

    df = pd.get_dummies(df, drop_first=True, dtype=int)

    if "SalePrice" in df.columns:
        target_series = df["SalePrice"]
        features_df = df.drop(columns=["SalePrice"])
    else:
        raise ValueError("SalePrice column not found in dataset")

    feature_column_names = features_df.columns.tolist()

    return features_df, target_series, feature_column_names
