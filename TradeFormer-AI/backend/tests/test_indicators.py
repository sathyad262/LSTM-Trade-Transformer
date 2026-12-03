"""Unit tests for the Technical Indicator Engine and XGBoost+SHAP feature selector."""

import numpy as np
import pandas as pd

from app.data.binance_client import BinanceDataClient
from app.features.indicators import MODEL_FEATURE_COLUMNS, compute_all_indicators, get_valid_model_dataframe
from app.features.selector import select_features_xgboost_shap
from app.preprocessing.pipeline import clean_ohlcv_dataframe


def test_all_required_indicators_computed_accurately():
    raw = pd.DataFrame(BinanceDataClient._generate_labelled_sample_data("BTCUSDT", "1h", count=400))
    cleaned, _ = clean_ohlcv_dataframe(raw)
    ind = compute_all_indicators(cleaned)

    required_raw = [
        "sma_20", "sma_50", "ema_9", "ema_21", "ema_50", "ema_200",
        "rsi_14", "macd", "macd_signal", "macd_hist", "stoch_k", "stoch_d",
        "atr_14", "bb_upper", "bb_lower", "bb_width", "rolling_std_20",
        "obv", "vwap", "mfi_14", "volume_ma_20", "volume_change_pct",
    ]
    for col in required_raw:
        assert col in ind.columns, f"Missing indicator column {col}"

    valid = get_valid_model_dataframe(ind)
    assert len(valid) > 150
    assert (valid["rsi_14"].between(0.0, 100.0)).all()
    assert (valid["mfi_14"].between(0.0, 100.0)).all()
    assert (valid["bb_upper"] >= valid["bb_lower"]).all()
    assert (valid["atr_14"] > 0).all()
    assert np.allclose(valid["macd_hist"], valid["macd"] - valid["macd_signal"], atol=1e-6)


def test_xgboost_shap_feature_selection():
    raw = pd.DataFrame(BinanceDataClient._generate_labelled_sample_data("ETHUSDT", "1h", count=450))
    cleaned, _ = clean_ohlcv_dataframe(raw)
    valid = get_valid_model_dataframe(compute_all_indicators(cleaned))
    y = np.log(valid["close"].shift(-1) / valid["close"]).dropna()
    X = valid.loc[y.index, MODEL_FEATURE_COLUMNS]

    res = select_features_xgboost_shap(X, y.values)
    assert len(res["selected_features"]) >= 10
    assert len(res["rankings"]) == len(MODEL_FEATURE_COLUMNS)
    assert all(r["shap_importance"] >= 0 for r in res["rankings"])
