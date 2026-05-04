"""
data_cleaning.py
----------------
Loads and cleans the Amazon Products Sales dataset.
Handles nulls, encodes categorical flags, and returns
a model-ready DataFrame.
"""

import pandas as pd
import numpy as np


# ── Column definitions ────────────────────────────────────────────────────────
NUMERIC_COLS = [
    "product_rating", "total_reviews", "purchased_last_month",
    "discounted_price", "original_price", "discount_percentage",
]
DROP_COLS = [
    "product_title", "product_image_url", "product_page_url",
    "data_collected_at", "delivery_date", "sustainability_tags",
    "buy_box_availability",
]
TARGET_SALES   = "purchased_last_month"
TARGET_RATING  = "product_rating"


def load_and_clean(filepath: str) -> pd.DataFrame:
    """
    Load, clean and encode the Amazon Products dataset.

    Steps:
        1. Load CSV.
        2. Drop high-null / non-informative columns.
        3. Impute numeric nulls with median.
        4. Encode binary flags (is_best_seller, is_sponsored, has_coupon).
        5. Drop remaining rows with nulls in key columns.
        6. Log-transform heavy-tailed numerics.
        7. Cap extreme outliers at 99th percentile.

    Args:
        filepath: Path to the raw CSV.

    Returns:
        Cleaned pd.DataFrame with all features ready for modelling.
    """
    df = pd.read_csv(filepath)
    print(f"[data_cleaning] Raw shape: {df.shape}")

    # ── 1. Drop non-informative columns ──────────────────────────────────────
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # ── 2. Encode binary / categorical flags ─────────────────────────────────
    # is_best_seller  →  1 if tagged as "Best Seller", else 0
    df["is_best_seller_flag"] = (df["is_best_seller"] == "Best Seller").astype(int)

    # is_deal  →  1 if any promotional badge present
    df["is_deal"] = (~df["is_best_seller"].isin(["No Badge", "Organic"])).astype(int)

    # is_sponsored  →  1 if "Sponsored", else 0
    df["is_sponsored_flag"] = (df["is_sponsored"] == "Sponsored").astype(int)

    # has_coupon  →  1 if any coupon attached
    df["has_coupon_flag"] = (df["has_coupon"] != "No Coupon").astype(int)

    df.drop(columns=["is_best_seller", "is_sponsored", "has_coupon"], inplace=True)

    # ── 3. Impute numeric nulls with median ───────────────────────────────────
    for col in NUMERIC_COLS:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # ── 4. Drop rows still missing the target or price ───────────────────────
    key_cols = ["discounted_price", "original_price", "product_rating", "product_category"]
    df.dropna(subset=key_cols, inplace=True)

    # ── 5. Cap outliers at 99th percentile ───────────────────────────────────
    for col in ["total_reviews", "purchased_last_month", "discounted_price", "original_price"]:
        if col in df.columns:
            cap = df[col].quantile(0.99)
            df[col] = df[col].clip(upper=cap)

    # ── 6. Derived features ───────────────────────────────────────────────────
    df["price_ratio"]    = df["discounted_price"] / (df["original_price"] + 1e-9)
    df["log_reviews"]    = np.log1p(df["total_reviews"])
    df["log_sales"]      = np.log1p(df["purchased_last_month"])
    df["log_price"]      = np.log1p(df["discounted_price"])
    df["review_density"] = df["total_reviews"] / (df["discounted_price"] + 1)

    df.reset_index(drop=True, inplace=True)
    print(f"[data_cleaning] Clean shape : {df.shape}")
    print(f"[data_cleaning] Categories  : {df['product_category'].nunique()}")
    print(f"[data_cleaning] Nulls left  : {df.isnull().sum().sum()}")

    return df
