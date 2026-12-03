"""
Leak-free multi-task target construction for TradeFormer AI.

Targets at decision candle t predict t+1 (or forward horizon starting at t+1):
  1. Price movement: next_log_return = ln(P(t+1) / P(t))
  2. Market regime (3 classes): 0=Bearish, 1=Sideways, 2=Bullish using configurable neutral zone
  3. Volatility: future realized volatility (continuous + 3-class quantile boundaries fitted on train ONLY)
  4. Risk score: normalized composite risk score [0, 100] (scaled to [0, 1] for sigmoid head)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


REGIME_LABELS = {0: "Bearish", 1: "Sideways", 2: "Bullish"}
VOLATILITY_LABELS = {0: "Low", 1: "Medium", 2: "High"}


def build_multitask_targets(
    df: pd.DataFrame,
    train_end_idx: int,
    neutral_return_threshold: float | None = None,
    vol_horizon: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Construct multi-task targets strictly without leaking future statistics into thresholds.
    All quantile/neutral-zone thresholds are computed exclusively from `df.iloc[:train_end_idx]`.
    Drops final rows where forward targets are unavailable.
    """
    out = df.copy().reset_index(drop=True)
    close = out["close"].astype(float)

    # 1. Next-candle log return (t -> t+1)
    next_ret = np.log(close.shift(-1) / close)
    out["target_next_log_return"] = next_ret

    # 2. Market regime labels (0=Bearish, 1=Sideways, 2=Bullish)
    train_rets = next_ret.iloc[: max(50, train_end_idx)].dropna()
    if neutral_return_threshold is None:
        # Adaptive neutral zone = 0.35 * training std of returns (realistic crypto deadband)
        neutral_return_threshold = float(max(0.0005, 0.35 * float(train_rets.std())))

    regime = np.ones(len(out), dtype=np.int64)  # default Sideways (1)
    regime[next_ret > neutral_return_threshold] = 2  # Bullish
    regime[next_ret < -neutral_return_threshold] = 0  # Bearish
    out["target_regime"] = regime

    # 3. Future realized volatility over next `vol_horizon` candles (starting at t+1)
    future_sq = (next_ret ** 2)
    future_rv = np.sqrt(
        future_sq.iloc[::-1].rolling(window=vol_horizon, min_periods=1).mean().iloc[::-1]
    )
    out["target_vol_cont"] = future_rv.fillna(0.0)

    train_rv = out["target_vol_cont"].iloc[: max(50, train_end_idx)]
    q_low = float(train_rv.quantile(0.33))
    q_high = float(train_rv.quantile(0.67))
    if q_high <= q_low:
        q_high = q_low + 1e-4

    vol_class = np.ones(len(out), dtype=np.int64)  # Medium
    vol_class[out["target_vol_cont"] <= q_low] = 0  # Low
    vol_class[out["target_vol_cont"] >= q_high] = 2  # High
    out["target_vol_class"] = vol_class

    # 4. Normalized current volatility proxy (ATR% + Rolling Std) for DVA dynamic lambda
    # Strictly past/current info at candle t, scaled using ONLY training quantiles!
    atr_pct = out["atr_pct"].astype(float)
    rstd = out["rolling_std_20"].astype(float)
    raw_vol_proxy = 0.5 * atr_pct + 0.5 * rstd

    vp_train = raw_vol_proxy.iloc[: max(50, train_end_idx)]
    vp_p05 = float(vp_train.quantile(0.05))
    vp_p95 = float(vp_train.quantile(0.95))
    denom = max(vp_p95 - vp_p05, 1e-6)
    vol_proxy_norm = np.clip((raw_vol_proxy - vp_p05) / denom, 0.0, 1.0)
    out["vol_proxy_norm"] = vol_proxy_norm.fillna(0.5)

    # 5. Composite risk target in [0, 1] (maps to 0..100 risk score)
    # Combines future realized volatility, downside magnitude, current ATR%, and bearish regime stress
    rv_norm = np.clip((out["target_vol_cont"] - vp_p05) / denom, 0.0, 1.0)
    downside = np.clip((-next_ret) / max(float(train_rets.std()) * 2.5, 1e-5), 0.0, 1.0).fillna(0.0)
    regime_stress = np.where(regime == 0, 0.85, np.where(regime == 1, 0.45, 0.25))
    risk_01 = np.clip(0.35 * vol_proxy_norm + 0.35 * rv_norm + 0.20 * downside + 0.10 * regime_stress, 0.0, 1.0)
    out["target_risk_01"] = risk_01.fillna(0.5)

    # Drop the final row where next_ret is NaN
    out = out.dropna(subset=["target_next_log_return"]).reset_index(drop=True)

    metadata = {
        "neutral_return_threshold": round(neutral_return_threshold, 6),
        "vol_q_low": round(q_low, 6),
        "vol_q_high": round(q_high, 6),
        "vol_proxy_p05": round(vp_p05, 6),
        "vol_proxy_p95": round(vp_p95, 6),
    }
    return out, metadata
