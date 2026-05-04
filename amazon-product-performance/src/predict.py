"""
predict.py
----------
Uses the trained model to:
  1. Score every product in the dataset.
  2. Identify top-performing products per category.
  3. Generate actionable business insights.
  4. Output a ranked predictions CSV.
"""

import os
import numpy as np
import pandas as pd


def score_products(model, scaler, df_original: pd.DataFrame, feat_data: dict) -> pd.DataFrame:
    """
    Attach predicted sales scores to the original DataFrame.

    Args:
        model       : Trained sklearn estimator.
        scaler      : Fitted StandardScaler.
        df_original : Cleaned DataFrame (from data_cleaning).
        feat_data   : Output of feature_engineering.encode_and_build().

    Returns:
        DataFrame with 'predicted_log_sales' and 'predicted_sales' columns.
    """
    X_full = feat_data["df_encoded"][feat_data["feature_names"]].values
    X_full_scaled = scaler.transform(X_full)

    preds_log = model.predict(X_full_scaled)
    preds_raw = np.expm1(np.clip(preds_log, 0, None))

    scored = feat_data["df_encoded"].copy()
    scored["predicted_log_sales"] = preds_log
    scored["predicted_sales"]     = preds_raw.round(0)

    return scored


def top_products_per_category(scored_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Return top-n products per category by predicted sales."""
    if "product_category" not in scored_df.columns:
        return scored_df.nlargest(n * 5, "predicted_sales")

    top = (scored_df
           .sort_values("predicted_sales", ascending=False)
           .groupby("product_category")
           .head(n)
           .reset_index(drop=True))
    return top[["product_category", "log_price", "log_reviews",
                "discount_percentage", "is_best_seller_flag",
                "predicted_sales", "product_rating"]
               if "product_rating" in top.columns else
               ["product_category", "log_price", "predicted_sales"]]


def business_insights(df: pd.DataFrame, scored_df: pd.DataFrame) -> dict:
    """
    Compute actionable metrics for the business report.

    Returns dict with KPIs, top categories, pricing sweet spots, etc.
    """
    insights = {}

    # ── Category level ────────────────────────────────────────────────────────
    cat_stats = df.groupby("product_category").agg(
        median_sales=("purchased_last_month", "median"),
        mean_rating=("product_rating", "mean"),
        mean_price=("discounted_price", "mean"),
        n_products=("product_rating", "count"),
    ).dropna()

    insights["top_cat_by_sales"]  = cat_stats.nlargest(3, "median_sales")["median_sales"].to_dict()
    insights["top_cat_by_rating"] = cat_stats.nlargest(3, "mean_rating")["mean_rating"].to_dict()
    insights["best_category"]     = cat_stats["median_sales"].idxmax()

    # ── Price sweet spot ──────────────────────────────────────────────────────
    df_ps = df[df["purchased_last_month"] > 0].copy()
    df_ps["price_bucket"] = pd.cut(
        df_ps["discounted_price"],
        bins=[0, 20, 50, 100, 200, 500, 10000],
        labels=["$0-20", "$20-50", "$50-100", "$100-200", "$200-500", "$500+"]
    )
    bucket = df_ps.groupby("price_bucket", observed=True)["purchased_last_month"].median()
    insights["best_price_bucket"]       = str(bucket.idxmax())
    insights["best_price_bucket_sales"] = float(bucket.max())

    # ── Discount impact ───────────────────────────────────────────────────────
    disc_yes = df[df["discount_percentage"] > 0]["purchased_last_month"].median()
    disc_no  = df[df["discount_percentage"] == 0]["purchased_last_month"].median()
    insights["discount_lift_pct"] = round((disc_yes - disc_no) / (disc_no + 1) * 100, 1)

    # ── Best seller impact ───────────────────────────────────────────────────
    bs_yes = df[df["is_best_seller_flag"] == 1]["purchased_last_month"].median()
    bs_no  = df[df["is_best_seller_flag"] == 0]["purchased_last_month"].median()
    insights["best_seller_lift"] = round(float(bs_yes - bs_no), 0)

    # ── Review impact ─────────────────────────────────────────────────────────
    corr_rev = df[["total_reviews", "purchased_last_month"]].dropna().corr().iloc[0, 1]
    insights["review_sales_corr"] = round(corr_rev, 3)

    # ── Overall KPIs ─────────────────────────────────────────────────────────
    insights["total_products"]  = len(df)
    insights["avg_rating"]      = round(float(df["product_rating"].mean()), 2)
    insights["avg_price"]       = round(float(df["discounted_price"].mean()), 2)
    insights["median_sales"]    = round(float(df["purchased_last_month"].median()), 0)

    print("\n[predict] Business Insights ─────────────────────────────")
    print(f"  Best category by sales : {insights['best_category']}")
    print(f"  Best price bucket      : {insights['best_price_bucket']}")
    print(f"  Discount sales lift    : +{insights['discount_lift_pct']}%")
    print(f"  Best Seller median lift: +{insights['best_seller_lift']} units/mo")
    print(f"  Review-Sales corr      : {insights['review_sales_corr']}")

    return insights


def save_predictions(scored_df: pd.DataFrame, output_path: str = "outputs/predictions.csv") -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_cols = [c for c in ["product_category", "log_price", "discount_percentage",
                             "is_best_seller_flag", "product_rating", "log_reviews",
                             "predicted_sales"] if c in scored_df.columns]
    scored_df[out_cols].to_csv(output_path, index=False)
    print(f"[predict] Predictions saved → {output_path}")
