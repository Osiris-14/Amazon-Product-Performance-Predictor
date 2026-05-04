"""
train_model.py
--------------
Trains two models:
  • Ridge Regression  — fast baseline
  • Random Forest Regressor — captures non-linear patterns

Evaluates both on a chronological-style random 80/20 split
and returns the best performer along with feature importances.
"""

import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    if label:
        print(f"  [{label}] MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}


def train(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list,
    model_path: str = "outputs/model.pkl",
    random_state: int = 42,
) -> dict:
    """
    Train Ridge and Random Forest, pick the winner by R², persist it.

    Args:
        X            : Scaled feature matrix.
        y            : Target array.
        feature_names: Feature column names (for importances).
        model_path   : Where to save the best model as pickle.
        random_state : RNG seed.

    Returns:
        dict with best_model, metrics, feature_importances,
        X_test, y_test, y_pred, split info.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )

    print("\n[train_model] ── Training ──────────────────────────────────")
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # ── Ridge Regression ─────────────────────────────────────────────────────
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train, y_train)
    y_pred_ridge = ridge.predict(X_test)
    m_ridge = _metrics(y_test, y_pred_ridge, "Ridge")

    # ── Random Forest ────────────────────────────────────────────────────────
    rf = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        n_jobs=-1, random_state=random_state
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    m_rf = _metrics(y_test, y_pred_rf, "RandomForest")

    # ── Gradient Boosting ─────────────────────────────────────────────────────
    gb = GradientBoostingRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=random_state
    )
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    m_gb = _metrics(y_test, y_pred_gb, "GradientBoosting")

    # ── Pick best by R² ───────────────────────────────────────────────────────
    candidates = [
        ("Ridge",           ridge, m_ridge, y_pred_ridge),
        ("RandomForest",    rf,    m_rf,    y_pred_rf),
        ("GradientBoosting",gb,    m_gb,    y_pred_gb),
    ]
    best_name, best_model, best_metrics, best_pred = max(
        candidates, key=lambda t: t[2]["R2"]
    )
    print(f"\n  ✅ Best model: {best_name}  (R²={best_metrics['R2']})")

    # ── Feature importances ───────────────────────────────────────────────────
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    else:
        importances = np.abs(best_model.coef_)

    fi = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1], reverse=True
    )

    # ── Cross-validation ─────────────────────────────────────────────────────
    cv_scores = cross_val_score(best_model, X, y, cv=5, scoring="r2")
    print(f"  CV R² (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Persist ───────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"model": best_model, "name": best_name}, f)
    print(f"  Model saved → {model_path}")

    return {
        "best_model":          best_model,
        "best_name":           best_name,
        "metrics":             best_metrics,
        "metrics_ridge":       m_ridge,
        "metrics_rf":          m_rf,
        "metrics_gb":          m_gb,
        "feature_importances": fi,
        "X_train":             X_train,
        "X_test":              X_test,
        "y_train":             y_train,
        "y_test":              y_test,
        "y_pred":              best_pred,
        "cv_mean":             round(cv_scores.mean(), 4),
        "cv_std":              round(cv_scores.std(), 4),
    }
