"""
Completed-candle multi-task inference engine.
Loads saved PyTorch checkpoints + fitted train-only scalers and outputs:
  - Next-candle log return, reconstructed price, expected % change
  - Market regime softmax probabilities (Bullish/Bearish/Sideways) + distinct entropy-based confidence
  - Volatility class & continuous volatility forecast
  - Normalized risk score (0-100)
  - Out-of-sample actual-vs-predicted trajectory on recent closed candles
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from app.config import get_device
from app.features.indicators import compute_all_indicators, get_valid_model_dataframe
from app.models.factory import MODEL_CATALOG, create_model
from app.preprocessing.pipeline import FeatureScalerSuite, clean_ohlcv_dataframe
from app.training.targets import REGIME_LABELS, VOLATILITY_LABELS


def load_model_bundle(checkpoint_path: str | Path) -> Tuple[torch.nn.Module, FeatureScalerSuite, Dict[str, Any]]:
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = get_device()
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = create_model(
        model_key=payload["model_key"],
        input_dim=int(payload["input_dim"]),
        d_model=int(payload["d_model"]),
        num_heads=int(payload["num_heads"]),
        hidden_size=int(payload["hidden_size"]),
        dropout=float(payload["dropout"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()

    scaler_path = Path(payload["scaler_path"])
    with open(scaler_path, "rb") as sf:
        scaler_suite: FeatureScalerSuite = pickle.load(sf)

    return model, scaler_suite, payload


def _compute_signal_confidence(regime_probs: np.ndarray, pred_log_ret: float, ret_scale: float) -> float:
    """
    Distinct from calibrated softmax probability:
    Combines normalized inverse Shannon entropy of regime distribution with return magnitude z-score.
    Returns a 0..100 confidence indicator.
    """
    probs = np.clip(regime_probs, 1e-9, 1.0)
    entropy = -float(np.sum(probs * np.log(probs)))
    max_entropy = math.log(len(probs))
    certainty = max(0.0, 1.0 - entropy / max_entropy)
    mag_strength = min(1.0, abs(pred_log_ret) / max(ret_scale * 1.5, 1e-5))
    return round(float(np.clip((0.65 * certainty + 0.35 * mag_strength) * 100.0, 0.0, 100.0)), 2)


def run_inference_on_candles(
    raw_df: pd.DataFrame,
    checkpoint_path: str | Path,
    eval_window: int = 120,
) -> Dict[str, Any]:
    """
    Run completed-candle inference using a trained checkpoint bundle.
    Produces both the latest next-candle forecast and an actual-vs-predicted historical window.
    """
    model, scaler_suite, meta = load_model_bundle(checkpoint_path)
    device = get_device()

    cleaned_df, _ = clean_ohlcv_dataframe(raw_df)
    ind_df = compute_all_indicators(cleaned_df)
    valid_df = get_valid_model_dataframe(ind_df)

    lookback = int(meta["lookback"])
    selected_features: List[str] = list(meta["selected_features"])
    if len(valid_df) < lookback + 5:
        raise ValueError(f"Need at least {lookback + 5} valid candles for inference, got {len(valid_df)}.")

    X_raw = valid_df[selected_features].values.astype(np.float64)
    X_scaled = scaler_suite.transform_X(X_raw)
    ret_scale = float(scaler_suite.target_scaler.scale_[0]) if hasattr(scaler_suite.target_scaler, "scale_") else 0.01

    # Latest completed-candle window -> predicts next candle (t+1)
    latest_seq = torch.tensor(X_scaled[-lookback:], dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(latest_seq)

    pred_ret_sc = float(out["price_return"].cpu().item())
    pred_log_ret = float(scaler_suite.inverse_transform_target(np.array([pred_ret_sc]))[0])
    pred_log_ret = float(np.clip(pred_log_ret, -0.25, 0.25))

    current_price = float(valid_df["close"].iloc[-1])
    predicted_price = float(current_price * math.exp(pred_log_ret))
    expected_pct = ((predicted_price - current_price) / current_price) * 100.0

    reg_probs = torch.softmax(out["regime_logits"], dim=-1).cpu().numpy()[0]
    reg_idx = int(np.argmax(reg_probs))
    regime = REGIME_LABELS[reg_idx]

    vol_probs = torch.softmax(out["vol_logits"], dim=-1).cpu().numpy()[0]
    vol_cls = VOLATILITY_LABELS[int(np.argmax(vol_probs))]
    pred_vol = float(out["vol_cont"].cpu().item())
    risk_score = float(np.clip(out["risk_score"].cpu().item() * 100.0, 0.0, 100.0))

    signal_confidence = _compute_signal_confidence(reg_probs, pred_log_ret, ret_scale)

    # Historical rolling predictions over recent closed candles (actual vs predicted)
    start_i = max(lookback - 1, len(valid_df) - 1 - eval_window)
    end_i = len(valid_df) - 1  # has realized next candle at i+1
    seqs = [X_scaled[i - lookback + 1 : i + 1] for i in range(start_i, end_i)]
    series: List[Dict[str, Any]] = []
    regime_history: List[Dict[str, Any]] = []

    if seqs:
        batch_t = torch.tensor(np.asarray(seqs, dtype=np.float32)).to(device)
        with torch.no_grad():
            hist_out = model(batch_t)
        h_ret_sc = hist_out["price_return"].cpu().numpy()
        h_log_ret = np.clip(scaler_suite.inverse_transform_target(h_ret_sc), -0.25, 0.25)
        h_reg_probs = torch.softmax(hist_out["regime_logits"], dim=-1).cpu().numpy()
        h_vol_cont = hist_out["vol_cont"].cpu().numpy()
        h_risk = np.clip(hist_out["risk_score"].cpu().numpy() * 100.0, 0.0, 100.0)

        for k, row_idx in enumerate(range(start_i, end_i)):
            p_curr = float(valid_df["close"].iloc[row_idx])
            p_next_actual = float(valid_df["close"].iloc[row_idx + 1])
            p_next_pred = float(p_curr * math.exp(float(h_log_ret[k])))
            ts_next = int(valid_df["open_time"].iloc[row_idx + 1])
            r_probs = h_reg_probs[k]
            r_label = REGIME_LABELS[int(np.argmax(r_probs))]

            series.append(
                {
                    "open_time": ts_next,
                    "actual_price": round(p_next_actual, 4),
                    "predicted_price": round(p_next_pred, 4),
                    "predicted_log_return": round(float(h_log_ret[k]), 6),
                    "actual_log_return": round(float(math.log(p_next_actual / p_curr)), 6),
                    "predicted_volatility": round(float(h_vol_cont[k]), 6),
                    "risk_score": round(float(h_risk[k]), 2),
                }
            )
            regime_history.append(
                {
                    "open_time": ts_next,
                    "close": round(p_next_actual, 4),
                    "regime": r_label,
                    "bearish_prob": round(float(r_probs[0]), 4),
                    "sideways_prob": round(float(r_probs[1]), 4),
                    "bullish_prob": round(float(r_probs[2]), 4),
                }
            )

    latest_row = valid_df.iloc[-1]
    return {
        "symbol": meta["symbol"],
        "timeframe": meta["timeframe"],
        "model_key": meta["model_key"],
        "model_name": MODEL_CATALOG[meta["model_key"]]["name"],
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
        "confidence_note": "Entropy-based signal confidence (distinct from calibrated Softmax regime probabilities)",
        "predicted_volatility": round(pred_vol, 6),
        "volatility_class": vol_cls,
        "risk_score": round(risk_score, 2),
        "atr_14": round(float(latest_row["atr_14"]), 4),
        "atr_pct": round(float(latest_row["atr_pct"]), 6),
        "rolling_std_20": round(float(latest_row["rolling_std_20"]), 6),
        "actual_vs_predicted": series,
        "regime_history": regime_history,
    }
