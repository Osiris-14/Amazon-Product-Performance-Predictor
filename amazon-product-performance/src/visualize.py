"""
visualize.py
------------
Generates all project charts and saves them to outputs/plots/.
Charts:
  1. price_vs_sales.png       — Price vs Sales Volume (scatter + trend)
  2. rating_distribution.png  — Product Rating Distribution
  3. pred_vs_actual.png       — Predicted vs Actual (best model)
  4. feature_importance.png   — Top 15 Feature Importances
  5. category_performance.png — Sales & Rating by Category
  6. discount_impact.png      — Discount % vs Sales & Rating
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib

# Usar backend Agg solo si NO estamos dentro de un kernel de Jupyter/IPython
# (si el backend ya está configurado como inline, no lo sobreescribimos)
try:
    get_ipython  # type: ignore  # noqa: F821
    _in_jupyter = True
except NameError:
    _in_jupyter = False

if not _in_jupyter:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

warnings.filterwarnings("ignore")

# ── Style constants ───────────────────────────────────────────────────────────
BG      = "#0d1117"
BG2     = "#161b22"
GRID    = "#21262d"
TEXT    = "#e6edf3"
C1      = "#58a6ff"   # blue
C2      = "#3fb950"   # green
C3      = "#f78166"   # coral
C4      = "#d2a8ff"   # purple
C5      = "#ffa657"   # orange
PALETTE = [C1, C2, C3, C4, C5, "#79c0ff", "#56d364", "#ff7b72"]

def _setup_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(BG2)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(color=GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    if title:  ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    if xlabel: ax.set_xlabel(xlabel, fontsize=10)
    if ylabel: ax.set_ylabel(ylabel, fontsize=10)


def plot_price_vs_sales(df: pd.DataFrame, out_dir: str) -> str:
    """Chart 1 — Price vs Sales Volume scatter with trend line."""
    df_plot = df.dropna(subset=["discounted_price", "purchased_last_month"])
    df_plot = df_plot[df_plot["purchased_last_month"] > 0]

    # Sample for readability
    sample = df_plot.sample(min(3000, len(df_plot)), random_state=42)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor(BG)

    # Left: scatter by category
    ax = axes[0]
    _setup_ax(ax, "Price vs Monthly Sales Volume", "Discounted Price (USD)", "Purchases Last Month")
    cats = sample["product_category"].value_counts().head(6).index
    for i, cat in enumerate(cats):
        sub = sample[sample["product_category"] == cat]
        ax.scatter(sub["discounted_price"], sub["purchased_last_month"],
                   alpha=0.45, s=18, color=PALETTE[i], label=cat, zorder=3)

    # Trend line
    x = np.log1p(sample["discounted_price"])
    y = sample["purchased_last_month"]
    slope, intercept, r, *_ = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(np.expm1(xs), slope * xs + intercept,
            color=C3, linewidth=2, linestyle="--", label=f"Trend (r={r:.2f})", zorder=4)

    ax.set_yscale("log")
    ax.legend(fontsize=7, facecolor=BG2, edgecolor=GRID, labelcolor=TEXT)

    # Right: avg sales per price bucket
    ax2 = axes[1]
    _setup_ax(ax2, "Avg Monthly Sales by Price Bucket", "Price Range (USD)", "Avg Purchases / Month")
    df_plot["price_bucket"] = pd.cut(
        df_plot["discounted_price"],
        bins=[0, 20, 50, 100, 200, 500, 10000],
        labels=["$0-20", "$20-50", "$50-100", "$100-200", "$200-500", "$500+"]
    )
    bucket_avg = df_plot.groupby("price_bucket", observed=True)["purchased_last_month"].median().reset_index()
    bars = ax2.bar(bucket_avg["price_bucket"].astype(str),
                   bucket_avg["purchased_last_month"],
                   color=PALETTE[:len(bucket_avg)], edgecolor=BG, linewidth=0.5, alpha=0.9)
    for bar, val in zip(bars, bucket_avg["purchased_last_month"]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 f"{val:.0f}", ha="center", color=TEXT, fontsize=9)

    fig.tight_layout(pad=2.5)
    path = os.path.join(out_dir, "price_vs_sales.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[visualize] Saved: {path}")
    return path


def plot_rating_distribution(df: pd.DataFrame, out_dir: str) -> str:
    """Chart 2 — Rating distribution + breakdown by category."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor(BG)

    # Left: histogram
    ax = axes[0]
    _setup_ax(ax, "Product Rating Distribution", "Rating", "Number of Products")
    n, bins, patches = ax.hist(df["product_rating"].dropna(), bins=30,
                                color=C4, edgecolor=BG, linewidth=0.4, alpha=0.9)
    # Colour by quality zone
    for patch, left in zip(patches, bins[:-1]):
        if left < 3.5:
            patch.set_facecolor(C3)
        elif left < 4.0:
            patch.set_facecolor(C5)
        elif left < 4.5:
            patch.set_facecolor(C1)
        else:
            patch.set_facecolor(C2)

    mean_r = df["product_rating"].mean()
    ax.axvline(mean_r, color="white", linestyle="--", linewidth=1.5,
               label=f"Mean={mean_r:.2f}")
    ax.legend(facecolor=BG2, edgecolor=GRID, labelcolor=TEXT)

    # Right: avg rating per category
    ax2 = axes[1]
    _setup_ax(ax2, "Avg Rating by Category", "Category", "Avg Rating")
    cat_rating = (df.groupby("product_category")["product_rating"]
                  .agg(["mean", "count"])
                  .query("count >= 50")
                  .sort_values("mean"))
    colors_bar = [C3 if r < 4.2 else C1 if r < 4.5 else C2 for r in cat_rating["mean"]]
    ax2.barh(cat_rating.index, cat_rating["mean"], color=colors_bar,
             edgecolor=BG, linewidth=0.4, alpha=0.9)
    ax2.axvline(mean_r, color=C5, linestyle="--", linewidth=1.2,
                label=f"Overall mean={mean_r:.2f}")
    ax2.set_xlim(3.8, 5.0)
    for i, (val, cnt) in enumerate(zip(cat_rating["mean"], cat_rating["count"])):
        ax2.text(val + 0.01, i, f"{val:.2f} ({cnt:,})", va="center",
                 color=TEXT, fontsize=8)
    ax2.legend(facecolor=BG2, edgecolor=GRID, labelcolor=TEXT)

    fig.tight_layout(pad=2.5)
    path = os.path.join(out_dir, "rating_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[visualize] Saved: {path}")
    return path


def plot_pred_vs_actual(y_test: np.ndarray, y_pred: np.ndarray,
                        metrics: dict, target_label: str, out_dir: str) -> str:
    """Chart 3 — Predicted vs Actual with residuals."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.patch.set_facecolor(BG)

    # Left: scatter pred vs actual
    ax = axes[0]
    _setup_ax(ax, f"Predicted vs Actual — {target_label}",
              "Actual Values", "Predicted Values")
    ax.scatter(y_test, y_pred, alpha=0.35, s=12, color=C1, zorder=3, label="Predictions")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, color=C2, linewidth=1.8, label="Perfect fit", zorder=4)
    info = f"MAE={metrics['MAE']}  RMSE={metrics['RMSE']}  R²={metrics['R2']}"
    ax.text(0.03, 0.97, info, transform=ax.transAxes, va="top",
            color="#8b949e", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, alpha=0.7))
    ax.legend(facecolor=BG2, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    # Right: residual distribution
    ax2 = axes[1]
    residuals = y_pred - y_test
    _setup_ax(ax2, "Residual Distribution", "Residuals", "Frequency")
    ax2.hist(residuals, bins=40, color=C4, edgecolor=BG, linewidth=0.4, alpha=0.9)
    ax2.axvline(0, color=C3, linewidth=1.8, linestyle="--", label="Zero error")
    ax2.axvline(residuals.mean(), color=C5, linewidth=1.5,
                linestyle=":", label=f"Mean={residuals.mean():.3f}")
    ax2.legend(facecolor=BG2, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    fig.tight_layout(pad=2.5)
    path = os.path.join(out_dir, "pred_vs_actual.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[visualize] Saved: {path}")
    return path


def plot_feature_importance(feature_importances: list, out_dir: str) -> str:
    """Chart 4 — Top 15 feature importances (horizontal bar)."""
    top15 = feature_importances[:15]
    names  = [n.replace("cat_", "").replace("_", " ").title() for n, _ in top15]
    values = [v for _, v in top15]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG)
    _setup_ax(ax, "Top 15 Feature Importances", "Importance Score", "Feature")

    colors_fi = [C2 if v > np.median(values) else C1 for v in values]
    ax.barh(names[::-1], values[::-1], color=colors_fi[::-1],
            edgecolor=BG, linewidth=0.4, alpha=0.9)
    for i, (n, v) in enumerate(zip(names[::-1], values[::-1])):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", color=TEXT, fontsize=8.5)

    fig.tight_layout(pad=2)
    path = os.path.join(out_dir, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[visualize] Saved: {path}")
    return path


def plot_category_performance(df: pd.DataFrame, out_dir: str) -> str:
    """Chart 5 — Sales volume & rating heatmap by category."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor(BG)

    cat_stats = (df.groupby("product_category")
                 .agg(
                     median_sales=("purchased_last_month", "median"),
                     avg_rating=("product_rating", "mean"),
                     n_products=("product_rating", "count"),
                 )
                 .query("n_products >= 50")
                 .sort_values("median_sales", ascending=True))

    # Left: median sales
    ax = axes[0]
    _setup_ax(ax, "Median Monthly Sales by Category", "Median Purchases / Month", "")
    bars = ax.barh(cat_stats.index, cat_stats["median_sales"],
                   color=PALETTE[:len(cat_stats)], edgecolor=BG, alpha=0.9)
    for bar, val in zip(bars, cat_stats["median_sales"]):
        ax.text(val + 5, bar.get_y() + bar.get_height()/2,
                f"{val:.0f}", va="center", color=TEXT, fontsize=9)

    # Right: avg rating
    ax2 = axes[1]
    _setup_ax(ax2, "Average Rating by Category", "Average Rating", "")
    cat_sorted = cat_stats.sort_values("avg_rating", ascending=True)
    c_rating = [C3 if r < 4.3 else C1 if r < 4.6 else C2 for r in cat_sorted["avg_rating"]]
    ax2.barh(cat_sorted.index, cat_sorted["avg_rating"],
             color=c_rating, edgecolor=BG, alpha=0.9)
    ax2.set_xlim(4.0, 5.0)
    for i, (val, cnt) in enumerate(zip(cat_sorted["avg_rating"], cat_sorted["n_products"])):
        ax2.text(val + 0.005, i, f"{val:.2f}", va="center", color=TEXT, fontsize=9)

    fig.tight_layout(pad=2.5)
    path = os.path.join(out_dir, "category_performance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[visualize] Saved: {path}")
    return path


def plot_discount_impact(df: pd.DataFrame, out_dir: str) -> str:
    """Chart 6 — Discount % impact on sales and rating."""
    df_plot = df[df["discount_percentage"] >= 0].copy()
    df_plot["discount_bucket"] = pd.cut(
        df_plot["discount_percentage"],
        bins=[-1, 0, 5, 15, 30, 50, 100],
        labels=["No Disc.", "1-5%", "5-15%", "15-30%", "30-50%", "50%+"]
    )

    disc_stats = df_plot.groupby("discount_bucket", observed=True).agg(
        median_sales=("purchased_last_month", "median"),
        avg_rating=("product_rating", "mean"),
        n=("product_rating", "count"),
    ).dropna()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.patch.set_facecolor(BG)

    ax = axes[0]
    _setup_ax(ax, "Discount % vs Median Sales", "Discount Bucket", "Median Purchases / Month")
    ax.bar(disc_stats.index.astype(str), disc_stats["median_sales"],
           color=PALETTE[:len(disc_stats)], edgecolor=BG, alpha=0.9)
    for i, val in enumerate(disc_stats["median_sales"]):
        ax.text(i, val + 5, f"{val:.0f}", ha="center", color=TEXT, fontsize=9)

    ax2 = axes[1]
    _setup_ax(ax2, "Discount % vs Avg Rating", "Discount Bucket", "Avg Rating")
    ax2.plot(range(len(disc_stats)), disc_stats["avg_rating"],
             color=C2, linewidth=2.5, marker="o", markersize=8, markerfacecolor=C4)
    ax2.set_xticks(range(len(disc_stats)))
    ax2.set_xticklabels(disc_stats.index.astype(str), color=TEXT)
    ax2.set_ylim(4.0, 5.0)
    for i, val in enumerate(disc_stats["avg_rating"]):
        ax2.text(i, val + 0.01, f"{val:.2f}", ha="center", color=TEXT, fontsize=9)

    fig.tight_layout(pad=2.5)
    path = os.path.join(out_dir, "discount_impact.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[visualize] Saved: {path}")
    return path


def generate_all_charts(df, results, out_dir="outputs/plots") -> list:
    """Generate all 6 charts. Returns list of saved paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    paths.append(plot_price_vs_sales(df, out_dir))
    paths.append(plot_rating_distribution(df, out_dir))
    paths.append(plot_pred_vs_actual(
        results["y_test"], results["y_pred"],
        results["metrics"], "Monthly Sales (log)", out_dir
    ))
    paths.append(plot_feature_importance(results["feature_importances"], out_dir))
    paths.append(plot_category_performance(df, out_dir))
    paths.append(plot_discount_impact(df, out_dir))
    print(f"\n[visualize] All {len(paths)} charts saved to {out_dir}/")
    return paths
