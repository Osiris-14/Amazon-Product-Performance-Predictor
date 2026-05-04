# 🛒 Amazon Product Performance Predictor

> **Predict monthly sales volume for Amazon electronics products using price, reviews, category, and promotional signals — powered by an ensemble Machine Learning pipeline.**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-orange?logo=scikit-learn)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458?logo=pandas)
![matplotlib](https://img.shields.io/badge/matplotlib-3.8+-11557c)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📌 Business Problem

Amazon sellers face a critical challenge: **Which products will actually sell?**

Listing a product without understanding its demand potential leads to:
- Over-investment in slow-moving inventory
- Missed opportunities in high-demand categories
- Suboptimal pricing and discount strategies

This project solves that problem by training a model that predicts **monthly purchase volume** from product attributes available before launch — enabling smarter inventory, pricing, and category decisions.

---

## 📊 Charts Preview

| Price vs Sales | Rating Distribution |
|---|---|
| ![price](outputs/plots/price_vs_sales.png) | ![rating](outputs/plots/rating_distribution.png) |

| Predicted vs Actual | Feature Importance |
|---|---|
| ![pred](outputs/plots/pred_vs_actual.png) | ![fi](outputs/plots/feature_importance.png) |

| Category Performance | Discount Impact |
|---|---|
| ![cat](outputs/plots/category_performance.png) | ![disc](outputs/plots/discount_impact.png) |

---

## 📁 Project Structure

```
amazon-product-performance/
│
├── data/
│   └── amazon_products_sales_data_cleaned.csv
│
├── src/
│   ├── data_cleaning.py        # Null handling, encoding, feature derivation
│   ├── feature_engineering.py  # Feature matrix, one-hot encoding, scaling
│   ├── train_model.py          # Ridge, Random Forest, Gradient Boosting
│   ├── visualize.py            # 6 matplotlib charts
│   ├── predict.py              # Scoring, business insights, CSV export
│   └── report.py               # PDF report with ReportLab
│
├── outputs/
│   ├── plots/                  # 6 generated chart PNGs
│   ├── predictions.csv         # Scored product list
│   ├── report.pdf              # Full analysis PDF
│   └── model.pkl               # Serialized best model
│
├── requirements.txt
├── README.md
└── main.py                     # Pipeline entry point
```

---

## 🗂️ Dataset

| Attribute | Value |
|-----------|-------|
| Source | Amazon Electronics (scraped Aug 2025) |
| Raw rows | 42,675 product listings |
| Categories | 15 electronics sub-categories |
| Target variable | `purchased_last_month` (monthly sales proxy) |
| Key features | Price, Rating, Reviews, Category, Badges, Discounts |

---

## 🔧 Technologies

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading, cleaning, aggregation |
| `numpy` | Log-transforms, array operations |
| `scikit-learn` | Ridge, RandomForest, GradientBoosting, metrics |
| `matplotlib` | 6 professional dark-theme visualizations |
| `scipy` | Pearson correlation, trend lines |
| `reportlab` | Automated PDF report generation |

---

## ⚙️ ML Pipeline

```
Raw CSV
  → [data_cleaning]       Nulls, encoding, outlier capping, derived features
  → [feature_engineering] One-hot categories, StandardScaler, 25 features
  → [train_model]         Ridge | RandomForest | GradientBoosting — best wins
  → [visualize]           6 charts → outputs/plots/
  → [predict]             Score all products → predictions.csv
  → [report]              PDF report → outputs/report.pdf
```

---

## 📈 Model Performance

| Algorithm | MAE | RMSE | R² |
|-----------|-----|------|----|
| Ridge Regression | 0.634 | 0.848 | 0.499 |
| **Random Forest** | **0.258** | **0.508** | **0.820** |
| Gradient Boosting | 0.313 | 0.532 | 0.803 |

> Note: Targets are log-transformed (`log1p`) — MAE/RMSE are on the log scale. R²=0.82 means the model explains 82% of variance in monthly sales.

---

## 💡 Key Business Insights

| Insight | Finding |
|---------|---------|
| 🏆 Best category | **Power & Batteries** leads in median monthly sales |
| 💰 Price sweet spot | **$0–$20** range maximizes purchase volume |
| ⭐ Best Seller badge | Adds **+4,800 units/month** vs untagged products |
| 📝 Reviews matter | Pearson r = **0.315** with monthly sales |
| 🏷️ Discount impact | Discounted products show measurable sales lift |

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR-USERNAME/amazon-product-performance.git
cd amazon-product-performance

# 2. Virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Run pipeline
python main.py

# 5. Optional flags
python main.py --target rating           # Predict rating instead of sales
python main.py --data path/to/other.csv  # Custom dataset
```

---

## 📤 Outputs

```
outputs/plots/price_vs_sales.png       ← Price bucket analysis + scatter
outputs/plots/rating_distribution.png  ← Rating histogram + by category
outputs/plots/pred_vs_actual.png       ← Model accuracy + residuals
outputs/plots/feature_importance.png   ← Top 15 predictive features
outputs/plots/category_performance.png ← Sales & rating by category
outputs/plots/discount_impact.png      ← Discount % effect on sales/rating
outputs/predictions.csv               ← All products scored
outputs/report.pdf                     ← Full business report
outputs/model.pkl                      ← Serialized model for inference
```

---

## 🔮 Future Improvements

- [ ] NLP features from product title (TF-IDF, keyword flags)
- [ ] SHAP explainability for individual product scores
- [ ] Time-series component (weekly/seasonal trends)
- [ ] REST API endpoint (FastAPI) for real-time scoring
- [ ] Automated retraining pipeline with new data

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
