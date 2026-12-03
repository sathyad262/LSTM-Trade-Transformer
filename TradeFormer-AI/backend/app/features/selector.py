"""XGBoost + SHAP TreeExplainer feature selection fitted strictly on training data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap
import xgboost as xgb


def select_features_xgboost_shap(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    importance_quantile: float = 0.35,
    min_features: int = 10,
    max_features: int = 20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train XGBoost regressor on training data to predict next-candle log return,
    compute mean(|SHAP|) feature importance via TreeExplainer, and select top features.
    """
    feature_names = list(X_train.columns)
    X_np = np.nan_to_num(X_train.values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_np = np.nan_to_num(np.asarray(y_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    if len(X_np) < 40 or len(feature_names) <= min_features:
        rankings = [
            {"feature": f, "shap_importance": round(1.0 / max(1, len(feature_names)), 6), "xgb_gain": 0.0, "selected": True}
            for f in feature_names
        ]
        return {
            "selected_features": feature_names,
            "rankings": rankings,
            "threshold": 0.0,
            "method": "all_features_small_sample",
        }

    model = xgb.XGBRegressor(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=2,
        verbosity=0,
    )
    model.fit(X_np, y_np)

    # Subsample up to 400 rows for fast SHAP TreeExplainer evaluation on 8GB RAM laptops
    sample_size = min(400, len(X_np))
    X_eval = X_np[-sample_size:]

    method = "xgboost_shap_tree_explainer"
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_eval)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        mean_abs_shap = np.mean(np.abs(np.asarray(shap_values)), axis=0)
    except Exception:
        method = "xgboost_gain_fallback"
        mean_abs_shap = np.asarray(model.feature_importances_, dtype=np.float64)

    xgb_imp = np.asarray(model.feature_importances_, dtype=np.float64)
    total_shap = float(np.sum(mean_abs_shap))
    if total_shap <= 1e-12:
        mean_abs_shap = xgb_imp + 1e-6

    threshold = float(np.quantile(mean_abs_shap, importance_quantile))
    order = np.argsort(-mean_abs_shap)

    selected: List[str] = [feature_names[i] for i in order if mean_abs_shap[i] >= threshold]
    if len(selected) < min_features:
        selected = [feature_names[i] for i in order[: min(min_features, len(feature_names))]]
    elif len(selected) > max_features:
        selected = selected[:max_features]

    # Always preserve core return & volatility proxies if present
    for must_keep in ("log_return", "atr_pct", "rolling_std_20"):
        if must_keep in feature_names and must_keep not in selected:
            selected.append(must_keep)

    selected_set = set(selected)
    rankings = [
        {
            "feature": feature_names[i],
            "shap_importance": round(float(mean_abs_shap[i]), 6),
            "xgb_importance": round(float(xgb_imp[i]), 6),
            "selected": feature_names[i] in selected_set,
        }
        for i in order
    ]

    return {
        "selected_features": selected,
        "rankings": rankings,
        "threshold": round(threshold, 6),
        "method": method,
    }
