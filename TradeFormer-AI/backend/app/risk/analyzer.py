"""
Quantitative volatility and risk estimation module.

Computes:
  - ATR (absolute and percentage of price)
  - Current realized volatility (20-bar rolling std) & annualized proxy
  - Downside deviation (Sortino denominator)
  - Historical rolling maximum drawdown
  - Composite risk score (0-100) blending model risk, ATR, realized volatility, and regime
  - Volatility-adjusted position sizing recommendation
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from app.features.indicators import compute_all_indicators
from app.preprocessing.pipeline import clean_ohlcv_dataframe


def compute_max_drawdown(prices: np.ndarray) -> float:
    if len(prices) < 2:
        return 0.0
    cum_max = np.maximum.accumulate(prices)
    drawdowns = (prices - cum_max) / np.where(cum_max == 0, 1.0, cum_max)
    return float(abs(np.min(drawdowns)) * 100.0)


def analyze_market_risk(
    raw_df: pd.DataFrame,
    model_prediction: Optional[Dict[str, Any]] = None,
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = settings or {}
    risk_per_trade_pct = float(cfg.get("risk_per_trade_pct", 1.5))
    max_exposure_pct = float(cfg.get("max_position_exposure_pct", 25.0))
    sl_atr_mult = float(cfg.get("stop_loss_atr_mult", 1.5))

    cleaned, _ = clean_ohlcv_dataframe(raw_df)
    ind = compute_all_indicators(cleaned).dropna(subset=["atr_14", "rolling_std_20"]).reset_index(drop=True)
    if ind.empty:
        raise ValueError("Insufficient candles to compute risk metrics.")

    latest = ind.iloc[-1]
    close = float(latest["close"])
    atr_14 = float(latest["atr_14"])
    atr_pct = float(latest["atr_pct"])
    current_vol = float(latest["rolling_std_20"])

    rets = ind["log_return"].dropna().tail(100).values
    downside_rets = rets[rets < 0]
    downside_dev = float(np.sqrt(np.mean(downside_rets ** 2))) if len(downside_rets) > 0 else 0.0

    hist_mdd = compute_max_drawdown(ind["close"].tail(200).values)

    # Historical percentile of current ATR% for objective risk scaling
    atr_hist = ind["atr_pct"].dropna().tail(300).values
    p10 = float(np.percentile(atr_hist, 10)) if len(atr_hist) > 10 else 0.002
    p95 = float(np.percentile(atr_hist, 95)) if len(atr_hist) > 10 else 0.03
    atr_norm = float(np.clip((atr_pct - p10) / max(p95 - p10, 1e-6), 0.0, 1.0))

    dd_norm = float(np.clip(hist_mdd / 35.0, 0.0, 1.0))
    downside_norm = float(np.clip(downside_dev / max(current_vol * 1.8, 1e-5), 0.0, 1.0))

    if model_prediction:
        pred_vol = float(model_prediction.get("predicted_volatility", current_vol))
        model_risk = float(model_prediction.get("risk_score", 50.0))
        regime = str(model_prediction.get("regime", "Sideways"))
        vol_class = str(model_prediction.get("volatility_class", "Medium"))
        # Blend neural risk head with empirical market risk metrics
        empirical_risk = (0.45 * atr_norm + 0.30 * dd_norm + 0.25 * downside_norm) * 100.0
        composite_risk = float(np.clip(0.55 * model_risk + 0.45 * empirical_risk, 0.0, 100.0))
    else:
        pred_vol = current_vol
        regime = "Sideways"
        vol_class = "High" if atr_norm > 0.67 else ("Low" if atr_norm < 0.33 else "Medium")
        composite_risk = float(np.clip((0.50 * atr_norm + 0.25 * dd_norm + 0.25 * downside_norm) * 100.0, 0.0, 100.0))

    if composite_risk < 35:
        risk_level = "Low"
    elif composite_risk < 60:
        risk_level = "Moderate"
    elif composite_risk < 80:
        risk_level = "Elevated"
    else:
        risk_level = "Extreme"

    # Volatility-adjusted position sizing: risk_per_trade / stop_distance_pct, dampened by composite risk
    stop_dist_pct = max(sl_atr_mult * atr_pct * 100.0, 0.35)
    raw_pos_pct = (risk_per_trade_pct / stop_dist_pct) * 100.0
    risk_dampener = max(0.25, 1.0 - (composite_risk / 125.0))
    recommended_pos_pct = round(float(np.clip(raw_pos_pct * risk_dampener, 1.0, max_exposure_pct)), 2)

    # Rolling volatility history for charting
    tail_ind = ind.tail(120)
    vol_series = [
        {
            "open_time": int(r["open_time"]),
            "atr_pct": round(float(r["atr_pct"]) * 100.0, 4),
            "rolling_vol_pct": round(float(r["rolling_std_20"]) * 100.0, 4),
            "bb_width_pct": round(float(r["bb_width"]) * 100.0, 4),
        }
        for _, r in tail_ind.iterrows()
    ]

    return {
        "current_price": round(close, 4),
        "atr_14": round(atr_14, 4),
        "atr_pct": round(atr_pct * 100.0, 4),
        "current_volatility_pct": round(current_vol * 100.0, 4),
        "predicted_volatility_pct": round(pred_vol * 100.0, 4),
        "volatility_class": vol_class,
        "downside_deviation_pct": round(downside_dev * 100.0, 4),
        "historical_max_drawdown_pct": round(hist_mdd, 2),
        "risk_score": round(composite_risk, 2),
        "risk_level": risk_level,
        "regime": regime,
        "recommended_position_size_pct": recommended_pos_pct,
        "max_position_exposure_pct": max_exposure_pct,
        "risk_per_trade_pct": risk_per_trade_pct,
        "stop_distance_pct": round(stop_dist_pct, 2),
        "volatility_series": vol_series,
    }
