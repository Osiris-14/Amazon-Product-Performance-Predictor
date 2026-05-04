"""
feature_engineering.py
-----------------------
Builds the final feature matrix for modelling.
Encodes the product_category via one-hot encoding,
assembles feature sets for two prediction targets:
  1. purchased_last_month  (sales volume — regression)
  2. product_rating        (quality score — regression)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# ── Feature lists ─────────────────────────────────────────────────────────────
BASE_FEATURES = [
    "log_price",
    "log_reviews",
    "discount_percentage",
    "price_ratio",
    "review_density",
    "is_best_seller_flag",
    "is_deal",
    "is_sponsored_flag",
    "has_coupon_flag",
    "product_rating",       # used when predicting sales
]

SALES_TARGET  = "log_sales"
RATING_TARGET = "product_rating"


def encode_and_build(df: pd.DataFrame, target: str = "sales") -> dict:
    """
    One-hot encode product_category and return X / y arrays.

    Args:
        df     : Cleaned DataFrame from data_cleaning.load_and_clean().
        target : 'sales' → predict log_sales
                 'rating' → predict product_rating

    Returns:
        dict with keys: X, y, feature_names, scaler, df_encoded
    """
    df_enc = pd.get_dummies(df, columns=["product_category"], prefix="cat", dtype=int)
    cat_cols = [c for c in df_enc.columns if c.startswith("cat_")]

    if target == "sales":
        feat_cols = [f for f in BASE_FEATURES if f != "log_sales"] + cat_cols
        y_col     = SALES_TARGET
    else:  # rating
        feat_cols = [f for f in BASE_FEATURES if f != "product_rating"] + cat_cols
        y_col     = RATING_TARGET

    # Keep only rows where both X and y are non-null
    cols_needed = feat_cols + [y_col]
    df_model = df_enc[cols_needed].dropna()

    X = df_model[feat_cols].values
    y = df_model[y_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"[feature_engineering] Target  : {y_col}")
    print(f"[feature_engineering] Features: {len(feat_cols)}")
    print(f"[feature_engineering] Samples : {len(X)}")

    return {
        "X": X_scaled,
        "y": y,
        "X_raw": X,
        "feature_names": feat_cols,
        "scaler": scaler,
        "df_encoded": df_model,
        "y_col": y_col,
    }
