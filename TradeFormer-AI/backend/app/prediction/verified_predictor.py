"""
Strict Verified Checkpoint Inference Engine for AI Prediction.

Loads ONLY the exact verified checkpoint for (symbol, model_key, timeframe) from
CheckpointRegistry (never falls back across assets, timeframes, or architectures)
and produces BOTH:
  - Next-candle forecast + Regime + Volatility + Risk + Historical out-of-sample curve
  - True 5-minute, 15-minute, and 30-minute forecasts from the same completed reference candle
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from app.features.automated_features import compute_automated_features
from app.models.checkpoint_registry import CheckpointRegistry
from app.models.factory import MODEL_CATALOG
from app.prediction.predictor import _compute_signal_confidence
from app.training.targets import REGIME_LABELS, VOLATILITY_LABELS


def run_inference_on_verified_checkpoint(
    raw_df: pd.DataFrame,
    checkpoint_dir: str | Path,
    eval_window: int = 120,
    data_source: str = "binance",
) -> Dict[str, Any]:
    """Run verified PyTorch inference using an atomic CheckpointRegistry bundle."""
    registry = CheckpointRegistry()
    model, scaler_bundle, meta, device = registry.load_verified_bundle(checkpoint_dir)

    feat_df = compute_automated_features(raw_df)
    seq_len = int(meta["sequence_length"])
    feature_names: List[str] = list(meta["feature_names"])

    if len(feat_df) < seq_len + 5:
        raise ValueError(
            f"Need at least {seq_len + 5} completed candles after feature warmup, got {len(feat_df)}."
        )
    missing = [c for c in feature_names if c not in feat_df.columns]
    if missing:
        raise ValueError(f"Feature schema mismatch during inference: missing {missing}")

    X_raw = feat_df[feature_names].values.astype(np.float64)
    X_scaled = scaler_bundle.transform_X(X_raw)
    ret_scale = (
        float(scaler_bundle.next_ret_scaler.scale_[0])
        if hasattr(scaler_bundle.next_ret_scaler, "scale_")
        else 0.01
    )

    latest_seq = torch.tensor(X_scaled[-seq_len:], dtype=torch.float32).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        out = model(latest_seq)

    # 1. Next-candle prediction
    pred_next_sc = float(out["price_return"].cpu().item())
    pred_log_ret = float(np.clip(scaler_bundle.inverse_next_return(np.array([pred_next_sc]))[0], -0.25, 0.25))

    latest_row = feat_df.iloc[-1]
    current_price = float(latest_row["close"])
    predicted_price = float(current_price * math.exp(pred_log_ret))
    expected_pct = ((predicted_price - current_price) / current_price) * 100.0

    # 2. Multi-horizon (5m / 15m / 30m) forecasts from the same completed reference candle
    hor_sc = out["horizon_returns"].cpu().numpy()  # (1, 3)
    hor_lr = np.clip(scaler_bundle.inverse_horizons(hor_sc)[0], -0.15, 0.15)

    ref_close_ms = (
        int(latest_row["close_time"])
        if "close_time" in latest_row and pd.notna(latest_row["close_time"])
        else int(latest_row["open_time"]) + 60_000
    )
    if ref_close_ms % 60_000 >= 59_000:
        ref_close_ms = ((ref_close_ms // 60_000) + 1) * 60_000
    ref_dt = datetime.fromtimestamp(ref_close_ms / 1000.0, tz=timezone.utc)

    multi_horizon_forecasts: Dict[str, Dict[str, Any]] = {}
    for idx, (h_min, h_key) in enumerate(((5, "5m"), (15, "15m"), (30, "30m"))):
        r_h = float(hor_lr[idx])
        p_h = float(current_price * math.exp(r_h))
        pct_h = ((p_h / current_price) - 1.0) * 100.0
        direction = "BULLISH" if pct_h > 0.015 else ("BEARISH" if pct_h < -0.015 else "NEUTRAL")
        multi_horizon_forecasts[h_key] = {
            "horizon_minutes": h_min,
            "predicted_log_return": round(r_h, 6),
            "predicted_price": round(p_h, 4),
            "expected_change_percent": round(pct_h, 4),
            "direction": direction,
            "target_timestamp": (ref_dt + timedelta(minutes=h_min)).isoformat(),
        }

    # 3. Regime, volatility, risk
    reg_probs = torch.softmax(out["regime_logits"], dim=-1).cpu().numpy()[0]
    regime = REGIME_LABELS[int(np.argmax(reg_probs))]
    vol_probs = torch.softmax(out["vol_logits"], dim=-1).cpu().numpy()[0]
    vol_cls = VOLATILITY_LABELS[int(np.argmax(vol_probs))]
    pred_vol = float(out["vol_cont"].cpu().item())
    risk_score = float(np.clip(out["risk_score"].cpu().item() * 100.0, 0.0, 100.0))
    signal_confidence = _compute_signal_confidence(reg_probs, pred_log_ret, ret_scale)

    # 4. Out-of-sample rolling actual vs predicted curve
    start_i = max(seq_len - 1, len(feat_df) - 1 - eval_window)
    end_i = len(feat_df) - 1
    seqs = [X_scaled[i - seq_len + 1 : i + 1] for i in range(start_i, end_i)]
    series: List[Dict[str, Any]] = []
    regime_history: List[Dict[str, Any]] = []

    if seqs:
        batch_t = torch.tensor(np.asarray(seqs, dtype=np.float32)).to(device)
        with torch.inference_mode():
            hist_out = model(batch_t)
        h_lr = np.clip(scaler_bundle.inverse_next_return(hist_out["price_return"].cpu().numpy()), -0.25, 0.25)
        h_reg = torch.softmax(hist_out["regime_logits"], dim=-1).cpu().numpy()
        h_vol = hist_out["vol_cont"].cpu().numpy()
        h_risk = np.clip(hist_out["risk_score"].cpu().numpy() * 100.0, 0.0, 100.0)

        for k, row_idx in enumerate(range(start_i, end_i)):
            p_curr = float(feat_df["close"].iloc[row_idx])
            p_next_act = float(feat_df["close"].iloc[row_idx + 1])
            p_next_pred = float(p_curr * math.exp(float(h_lr[k])))
            ts_next = int(feat_df["open_time"].iloc[row_idx + 1])
            rp = h_reg[k]
            series.append(
                {
                    "open_time": ts_next,
                    "actual_price": round(p_next_act, 4),
                    "predicted_price": round(p_next_pred, 4),
                    "predicted_log_return": round(float(h_lr[k]), 6),
                    "actual_log_return": round(float(math.log(p_next_act / p_curr)), 6),
                    "predicted_volatility": round(float(h_vol[k]), 6),
                    "risk_score": round(float(h_risk[k]), 2),
                }
            )
            regime_history.append(
                {
                    "open_time": ts_next,
                    "close": round(p_next_act, 4),
                    "regime": REGIME_LABELS[int(np.argmax(rp))],
                    "bearish_prob": round(float(rp[0]), 4),
                    "sideways_prob": round(float(rp[1]), 4),
                    "bullish_prob": round(float(rp[2]), 4),
                }
            )

    return {
        "symbol": meta["asset"],
        "timeframe": meta["market_timeframe"],
        "model_key": meta["model_key"],
        "model_name": MODEL_CATALOG[meta["model_key"]]["name"],
        "checkpoint_id": meta["checkpoint_id"],
        "checkpoint_version": meta["version"],
        "candle_time": int(latest_row["open_time"]),
        "candle_mode": "completed_candle_only",
        "current_price": round(current_price, 4),
        "predicted_log_return": round(pred_log_ret, 6),
        "predicted_price": round(predicted_price, 4),
        "expected_pct_change": round(expected_pct, 4),
        "regime": regime,
        "bearish_prob": round(float(reg_probs[0]), 4),
        "sideways_prob": round(float(reg_probs[1]), 4),
        "bullish_prob": round(float(reg_probs[2]), 4),
        "confidence": signal_confidence,
        "confidence_note": "Entropy-based signal dispersion (distinct from calibrated Softmax regime probabilities)",
        "predicted_volatility": round(pred_vol, 6),
        "volatility_class": vol_cls,
        "risk_score": round(risk_score, 2),
        "atr_14": round(float(latest_row["atr_14"]), 4),
        "atr_pct": round(float(latest_row["atr_pct"]), 6),
        "rolling_std_20": round(float(latest_row["rolling_std_20"]), 6),
        "actual_vs_predicted": series,
        "regime_history": regime_history,
        "multi_horizon": {
            "symbol": meta["asset"],
            "input_timeframe": meta["market_timeframe"],
            "model": f"{MODEL_CATALOG[meta['model_key']]['name']} ({meta['checkpoint_id']})",
            "model_version": meta["version"],
            "reference_price": round(current_price, 4),
            "reference_timestamp": ref_dt.isoformat(),
            "forecast_generated_at": datetime.now(timezone.utc).isoformat(),
            "forecasts": multi_horizon_forecasts,
            "model_status": "READY",
            "data_status": "LIVE" if data_source == "binance" else "SAMPLE_HISTORICAL",
        },
    }
