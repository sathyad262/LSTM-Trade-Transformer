"""
Chronological expanding-window walk-forward validation.

For every fold:
  1. Expands the historical training window strictly chronologically
  2. Re-fits XGBoost + SHAP feature selection on fold training data ONLY
  3. Re-fits preprocessing scalers on fold training data ONLY
  4. Trains/calibrates the model and evaluates on the unseen future segment
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.config import get_device
from app.features.indicators import MODEL_FEATURE_COLUMNS, compute_all_indicators, get_valid_model_dataframe
from app.features.selector import select_features_xgboost_shap
from app.models.factory import create_model
from app.preprocessing.pipeline import (
    FeatureScalerSuite,
    build_sliding_windows,
    clean_ohlcv_dataframe,
)
from app.training.targets import build_multitask_targets
from app.training.trainer import (
    TrainingConfig,
    _fit_torch_model,
    evaluate_predictions_metrics,
    set_reproducible_seed,
)


def run_expanding_walk_forward(
    raw_df: pd.DataFrame,
    cfg: TrainingConfig,
    n_folds: int = 3,
    fold_epochs: int = 18,
) -> Dict[str, Any]:
    """Run expanding-window chronological walk-forward validation without look-ahead leakage."""
    set_reproducible_seed(cfg.seed)
    device = get_device()

    cleaned_df, _ = clean_ohlcv_dataframe(raw_df)
    ind_df = compute_all_indicators(cleaned_df)
    valid_df = get_valid_model_dataframe(ind_df)
    N = len(valid_df) - 1
    if N < 240:
        raise ValueError(f"Walk-forward requires at least 240 valid rows, got {N}.")

    initial_train = int(N * 0.55)
    remaining = N - initial_train
    fold_size = max(35, remaining // n_folds)

    fold_reports: List[Dict[str, Any]] = []
    agg_rmse, agg_mae, agg_mda, agg_acc = [], [], [], []

    for fold_idx in range(n_folds):
        train_end = initial_train + fold_idx * fold_size
        test_end = min(N, train_end + fold_size)
        val_start = int(train_end * 0.85)
        if test_end - train_end < 15 or val_start < cfg.lookback + 20:
            break

        target_df, _ = build_multitask_targets(valid_df.iloc[: test_end + 1], train_end_idx=val_start)
        actual_train_end = min(train_end, len(target_df) - 10)
        actual_val_start = min(val_start, actual_train_end - 15)

        candidate_cols = [c for c in MODEL_FEATURE_COLUMNS if c in target_df.columns]
        shap_res = select_features_xgboost_shap(
            target_df.iloc[:actual_val_start][candidate_cols],
            target_df.iloc[:actual_val_start]["target_next_log_return"].values,
            random_state=cfg.seed + fold_idx,
        )
        sel_feats = shap_res["selected_features"]

        X_all = target_df[sel_feats].values.astype(np.float64)
        y_ret_all = target_df["target_next_log_return"].values.astype(np.float64)
        scaler = FeatureScalerSuite(mode=cfg.scaler_mode)
        scaler.fit(X_all[:actual_val_start], y_ret_all[:actual_val_start], sel_feats)

        X_sc = scaler.transform_X(X_all)
        y_sc = scaler.transform_target(y_ret_all)
        y_reg = target_df["target_regime"].values.astype(np.int64)
        y_vc = target_df["target_vol_class"].values.astype(np.int64)
        y_vcont = target_df["target_vol_cont"].values.astype(np.float32)
        y_risk = target_df["target_risk_01"].values.astype(np.float32)
        vp = target_df["vol_proxy_norm"].values.astype(np.float32)

        lb = min(cfg.lookback, max(16, actual_val_start // 4))
        tr_pack = build_sliding_windows(X_sc, y_sc, y_reg, y_vc, y_vcont, y_risk, vp, lb, 0, actual_val_start)
        va_pack = build_sliding_windows(X_sc, y_sc, y_reg, y_vc, y_vcont, y_risk, vp, lb, actual_val_start, actual_train_end)
        te_pack = build_sliding_windows(X_sc, y_sc, y_reg, y_vc, y_vcont, y_risk, vp, lb, actual_train_end, len(target_df))

        fold_cfg = copy.deepcopy(cfg)
        fold_cfg.epochs = min(fold_epochs, cfg.epochs)
        fold_cfg.patience = 6

        model = create_model(
            cfg.model_key,
            input_dim=len(sel_feats),
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            hidden_size=cfg.hidden_size,
            dropout=cfg.dropout,
        )
        model, best_val, _ = _fit_torch_model(model, tr_pack, va_pack, fold_cfg, device)
        prices = target_df["close"].values
        te_metrics, _ = evaluate_predictions_metrics(model, te_pack, scaler, prices, device)

        if te_metrics:
            agg_rmse.append(te_metrics["rmse"])
            agg_mae.append(te_metrics["mae"])
            agg_mda.append(te_metrics["mda"])
            agg_acc.append(te_metrics["regime_accuracy"])

        fold_reports.append(
            {
                "fold": fold_idx + 1,
                "train_rows": int(actual_val_start),
                "val_rows": int(actual_train_end - actual_val_start),
                "test_rows": int(len(te_pack.X)),
                "selected_feature_count": len(sel_feats),
                "best_val_loss": round(best_val, 5),
                "test_metrics": te_metrics,
            }
        )

    return {
        "n_folds": len(fold_reports),
        "folds": fold_reports,
        "aggregate": {
            "mean_rmse": round(float(np.mean(agg_rmse)), 4) if agg_rmse else 0.0,
            "mean_mae": round(float(np.mean(agg_mae)), 4) if agg_mae else 0.0,
            "mean_mda": round(float(np.mean(agg_mda)), 2) if agg_mda else 0.0,
            "mean_regime_accuracy": round(float(np.mean(agg_acc)), 2) if agg_acc else 0.0,
        },
    }
