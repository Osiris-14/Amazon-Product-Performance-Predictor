"""
main.py
-------
Entry point for the Amazon Product Performance Predictor pipeline.

Usage:
    python main.py
    python main.py --data data/amazon_products_sales_data_cleaned.csv
    python main.py --target sales   # or 'rating'

Pipeline:
    1. Data Cleaning
    2. Feature Engineering
    3. Model Training (Ridge, RF, GradientBoosting)
    4. Visualization (6 charts)
    5. Prediction & Business Insights
    6. PDF Report
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_cleaning       import load_and_clean
from feature_engineering import encode_and_build
from train_model         import train
from visualize           import generate_all_charts
from predict             import score_products, business_insights, save_predictions
from report              import generate_report
from report_es           import generate_report_es


def parse_args():
    p = argparse.ArgumentParser(description="Amazon Product Performance Predictor")
    p.add_argument("--data",   default="data/amazon_products_sales_data_cleaned.csv")
    p.add_argument("--target", default="sales", choices=["sales", "rating"])
    p.add_argument("--model-out", default="outputs/model.pkl")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 65)
    print("  🛒  Amazon Product Performance Predictor")
    print("=" * 65)

    # ── 1. Clean ───────────────────────────────────────────────────────────────
    print("\n[1/6] Cleaning data …")
    df = load_and_clean(args.data)

    # ── 2. Feature Engineering ─────────────────────────────────────────────────
    print("\n[2/6] Engineering features …")
    feat_data = encode_and_build(df, target=args.target)

    # ── 3. Train ───────────────────────────────────────────────────────────────
    print("\n[3/6] Training models …")
    results = train(
        feat_data["X"], feat_data["y"],
        feat_data["feature_names"],
        model_path=args.model_out,
    )

    # Attach CV metrics to results for report
    results["metrics"]["cv_mean"] = results["cv_mean"]
    results["metrics"]["cv_std"]  = results["cv_std"]
    results["metrics"]["MAE_ridge"] = results["metrics_ridge"]["MAE"]
    results["metrics"]["RMSE_ridge"]= results["metrics_ridge"]["RMSE"]
    results["metrics"]["R2_ridge"]  = results["metrics_ridge"]["R2"]
    results["metrics"]["MAE_rf"]  = results["metrics_rf"]["MAE"]
    results["metrics"]["RMSE_rf"] = results["metrics_rf"]["RMSE"]
    results["metrics"]["R2_rf"]   = results["metrics_rf"]["R2"]
    results["metrics"]["MAE_gb"]  = results["metrics_gb"]["MAE"]
    results["metrics"]["RMSE_gb"] = results["metrics_gb"]["RMSE"]
    results["metrics"]["R2_gb"]   = results["metrics_gb"]["R2"]

    # ── 4. Visualize ───────────────────────────────────────────────────────────
    print("\n[4/6] Generating charts …")
    chart_paths = generate_all_charts(df, results, out_dir="outputs/plots")

    # ── 5. Predict & Insights ──────────────────────────────────────────────────
    print("\n[5/6] Scoring products & computing insights …")
    scored = score_products(
        results["best_model"], feat_data["scaler"], df, feat_data
    )
    insights = business_insights(df, scored)
    save_predictions(scored, "outputs/predictions.csv")

    # ── 6. Report (English) ────────────────────────────────────────────────────
    print("\n[6/7] Generating PDF report (English) …")
    generate_report(
        metrics=results["metrics"],
        insights=insights,
        chart_paths=chart_paths,
        output_path="outputs/report.pdf",
    )

    # ── 7. Report (Spanish) — saved inside outputs/plots/ ─────────────────────
    print("\n[7/7] Generando reporte PDF en Español …")
    generate_report_es(
        metrics=results["metrics"],
        insights=insights,
        chart_paths=chart_paths,
        output_path="outputs/plots/reporte_es.pdf",
    )

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ✅  Pipeline complete!")
    print("=" * 65)
    print(f"  📊 Charts         → outputs/plots/ (6 files)")
    print(f"  📄 Report (EN)    → outputs/report.pdf")
    print(f"  📄 Reporte (ES)   → outputs/plots/reporte_es.pdf")
    print(f"  📋 Predictions    → outputs/predictions.csv")
    print(f"  🤖 Model          → {args.model_out}")
    print(f"\n  Best model : {results['best_name']}")
    print(f"  MAE        : {results['metrics']['MAE']}")
    print(f"  R²         : {results['metrics']['R2']}")
    print(f"  CV R²      : {results['cv_mean']} ± {results['cv_std']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
