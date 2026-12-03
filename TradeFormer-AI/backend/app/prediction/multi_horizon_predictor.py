"""
Dedicated Multi-Horizon (5m / 15m / 30m) Inference Engine using 1-minute completed candles.

Strictly loads saved model weights, feature scaler, and config from:
  backend/saved_models/multi_horizon/<SYMBOL>/

Never generates fake or random predictions if the model is untrained or artifacts are missing.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from app.config import get_device
from app.data.binance_client import BinanceDataClient
from app.database.sqlite_db import SQLiteDatabase
from app.models.multi_horizon_transformer_lstm import MultiHorizonTransformerLSTM
from app.preprocessing.multi_horizon import (
    HORIZON_KEYS,
    HORIZONS,
    MultiHorizonFeatureScaler,
    clean_and_engineer_1m_features,
)
from app.training.train_multi_horizon import MODEL_DISPLAY_NAME, get_artifact_dir

logger = logging.getLogger(__name__)


class MultiHorizonModelNotTrainedError(FileNotFoundError):
    """Raised when a multi-horizon model checkpoint, scaler, or config is missing."""


def load_multi_horizon_artifacts(
    symbol: str,
) -> Tuple[MultiHorizonTransformerLSTM, MultiHorizonFeatureScaler, Dict[str, Any], torch.device]:
    art_dir = get_artifact_dir(symbol)
    weights_path = art_dir / "model_weights.pt"
    scaler_path = art_dir / "feature_scaler.pkl"
    config_path = art_dir / "config.json"

    missing = [p.name for p in (weights_path, scaler_path, config_path) if not p.exists()]
    if missing:
        raise MultiHorizonModelNotTrainedError(
            f"Multi-horizon 1m model for {symbol.upper()} is not trained (missing: {', '.join(missing)}). "
            f"Train it via POST /api/models/multi-horizon/train before running forecasts."
        )

    with open(config_path, "r", encoding="utf-8") as cf:
        config = json.load(cf)

    with open(scaler_path, "rb") as sf:
        scaler: MultiHorizonFeatureScaler = pickle.load(sf)

    arch = config["architecture"]
    model = MultiHorizonTransformerLSTM(
        input_dim=int(config["input_dim"]),
        d_model=int(arch["d_model"]),
        num_heads=int(arch["num_heads"]),
        num_encoder_layers=int(arch["num_encoder_layers"]),
        lstm_hidden_size=int(arch["lstm_hidden_size"]),
        lstm_layers=int(arch.get("lstm_layers", 2)),
        dropout=float(arch["dropout"]),
    )

    device = get_device()
    try:
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(device)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and device.type == "cuda":
            torch.cuda.empty_cache()
            device = torch.device("cpu")
            state_dict = torch.load(weights_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            model.to(device)
        else:
            raise

    model.eval()
    return model, scaler, config, device


def _classify_direction(expected_change_pct: float, neutral_band_pct: float = 0.015) -> str:
    if expected_change_pct > neutral_band_pct:
        return "BULLISH"
    if expected_change_pct < -neutral_band_pct:
        return "BEARISH"
    return "NEUTRAL"


def predict_multi_horizon(
    symbol: str = "BTCUSDT",
    db: Optional[SQLiteDatabase] = None,
    binance: Optional[BinanceDataClient] = None,
    raw_1m_df: Optional[pd.DataFrame] = None,
    data_source_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute 1-minute Multi-Horizon (5m / 15m / 30m) inference strictly on completed 1-minute candles.
    """
    symbol = symbol.upper()
    model, scaler, config, device = load_multi_horizon_artifacts(symbol)

    seq_len = int(config["seq_len"])
    feature_names: List[str] = list(config["feature_names"])

    # 1. Load latest completed 1-minute candles (extra buffer for indicator warmup)
    data_source = data_source_override or "binance"
    if raw_1m_df is None:
        if binance is None:
            raise RuntimeError("BinanceDataClient is required when raw_1m_df is not provided.")
        raw_1m_df, data_source = binance.fetch_latest_klines(
            symbol=symbol, timeframe="1m", limit=max(seq_len + 120, 200), closed_only=True
        )

    if raw_1m_df.empty:
        raise ValueError(f"No completed 1-minute candles available for {symbol}.")

    # 2. Validate & compute required 16 technical indicators
    validation = BinanceDataClient.validate_market_data(raw_1m_df, timeframe="1m")
    feat_df, _ = clean_and_engineer_1m_features(raw_1m_df)

    if len(feat_df) < seq_len:
        raise ValueError(
            f"Insufficient completed 1-minute candles after indicator warmup: "
            f"got {len(feat_df)}, require at least {seq_len}."
        )

    missing_cols = [c for c in feature_names if c not in feat_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required features for inference: {missing_cols}")

    # 3. Extract exact final `seq_len` completed candles and transform with saved scaler
    window_df = feat_df.tail(seq_len).reset_index(drop=True)
    X_raw = window_df[feature_names].values.astype(np.float64)
    if X_raw.shape != (seq_len, int(config["input_dim"])):
        raise ValueError(
            f"Incorrect feature dimensions: got {X_raw.shape}, expected {(seq_len, int(config['input_dim']))}"
        )

    X_scaled = scaler.transform_X(X_raw)
    input_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0)

    # 4. Run PyTorch inference with eval() + torch.inference_mode() and OOM CPU fallback
    model.eval()
    try:
        with torch.inference_mode():
            pred_scaled = model(input_tensor.to(device)).cpu().numpy()[0]
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and device.type == "cuda":
            torch.cuda.empty_cache()
            model.to(torch.device("cpu"))
            with torch.inference_mode():
                pred_scaled = model(input_tensor).cpu().numpy()[0]
        else:
            raise

    if pred_scaled.shape != (3,) or not np.all(np.isfinite(pred_scaled)):
        raise ValueError(f"Invalid non-finite model output received: {pred_scaled}")

    # 5. Inverse-transform to cumulative log returns
    pred_log_returns = scaler.inverse_transform_y(pred_scaled.reshape(1, 3))[0]
    pred_log_returns = np.clip(pred_log_returns, -0.15, 0.15)

    # 6. Reference candle close price & close timestamp (UTC)
    ref_row = window_df.iloc[-1]
    ref_price = float(ref_row["close"])
    ref_close_ms = (
        int(ref_row["close_time"])
        if "close_time" in ref_row and pd.notna(ref_row["close_time"])
        else int(ref_row["open_time"]) + 60_000
    )
    # Round close_time (e.g. :59.999) up to the clean minute boundary when within 1s
    if ref_close_ms % 60_000 >= 59_000:
        ref_close_ms = ((ref_close_ms // 60_000) + 1) * 60_000
    ref_dt = datetime.fromtimestamp(ref_close_ms / 1000.0, tz=timezone.utc)
    generated_at = datetime.now(timezone.utc).isoformat()

    forecasts: Dict[str, Dict[str, Any]] = {}
    for idx, (h_min, h_key) in enumerate(zip(HORIZONS, HORIZON_KEYS)):
        r_hat = float(pred_log_returns[idx])
        p_future = float(ref_price * math.exp(r_hat))
        pct_move = float(((p_future / ref_price) - 1.0) * 100.0)
        target_dt = ref_dt + timedelta(minutes=h_min)

        forecasts[h_key] = {
            "horizon_minutes": h_min,
            "predicted_log_return": round(r_hat, 6),
            "predicted_price": round(p_future, 4),
            "expected_change_percent": round(pct_move, 4),
            "direction": _classify_direction(pct_move),
            "target_timestamp": target_dt.isoformat(),
        }

    # Build genuine recent 1m actual price tail (last 45 minutes) so chart can connect history -> 5m/15m/30m
    recent_1m_prices = [
        {
            "timestamp": datetime.fromtimestamp(int(r["open_time"]) / 1000.0, tz=timezone.utc).isoformat(),
            "open_time": int(r["open_time"]),
            "actual_price": round(float(r["close"]), 4),
        }
        for _, r in feat_df.tail(45).iterrows()
    ]

    data_status = "LIVE" if data_source == "binance" else "SAMPLE_HISTORICAL"

    result = {
        "symbol": symbol,
        "input_timeframe": "1m",
        "model": config.get("model_name", MODEL_DISPLAY_NAME),
        "model_version": config.get("model_version", "1.0.0"),
        "reference_price": round(ref_price, 4),
        "reference_timestamp": ref_dt.isoformat(),
        "forecast_generated_at": generated_at,
        "forecasts": forecasts,
        "model_status": "READY",
        "data_status": data_status,
        "data_validation": validation,
        "recent_1m_prices": recent_1m_prices,
    }

    if db is not None:
        db.save_multi_horizon_forecast(result)

    return result
