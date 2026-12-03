"""
Rule-based risk-aware trading signal engine.

Paper-trading mode ONLY (never executes live exchange orders).
Decision rules:
  BUY:  predicted_return >= buy_return_threshold
        AND bullish_prob >= min_regime_probability
        AND risk_score <= max_risk_score
        AND drawdown below circuit breaker
  SELL: predicted_return <= sell_return_threshold
        AND bearish_prob >= min_regime_probability
        AND risk_score <= max_risk_score
  HOLD: uncertain predictions, conflicting signals, or excessive risk
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def generate_trading_signal(
    prediction: Dict[str, Any],
    settings: Optional[Dict[str, Any]] = None,
    current_drawdown_pct: float = 0.0,
) -> Dict[str, Any]:
    cfg = settings or {}
    buy_thr = float(cfg.get("buy_return_threshold", 0.001))
    sell_thr = float(cfg.get("sell_return_threshold", -0.001))
    min_prob = float(cfg.get("min_regime_probability", 0.45))
    max_risk = float(cfg.get("max_risk_score", 72.0))
    risk_per_trade = float(cfg.get("risk_per_trade_pct", 1.5))
    max_exposure = float(cfg.get("max_position_exposure_pct", 25.0))
    max_dd = float(cfg.get("max_drawdown_pct", 15.0))
    sl_mult = float(cfg.get("stop_loss_atr_mult", 1.5))
    tp_mult = float(cfg.get("take_profit_atr_mult", 2.5))

    price = float(prediction["current_price"])
    pred_ret = float(prediction["predicted_log_return"])
    bull_prob = float(prediction["bullish_prob"])
    bear_prob = float(prediction["bearish_prob"])
    risk_score = float(prediction["risk_score"])
    atr = float(prediction.get("atr_14", price * 0.015))
    atr_pct = max(atr / max(price, 1e-8), 0.002)

    reasons = []
    signal = "HOLD"

    if current_drawdown_pct >= max_dd:
        signal = "HOLD"
        reasons.append(f"Drawdown circuit breaker triggered ({current_drawdown_pct:.1f}% >= {max_dd:.1f}%)")
    elif risk_score > max_risk:
        signal = "HOLD"
        reasons.append(f"Risk score {risk_score:.1f} exceeds configured max threshold {max_risk:.1f}")
    elif pred_ret >= buy_thr and bull_prob >= min_prob and bull_prob > bear_prob:
        signal = "BUY"
        reasons.append(f"Positive forecast ({pred_ret*100:+.2f}%) aligned with Bullish probability ({bull_prob*100:.1f}%)")
    elif pred_ret <= sell_thr and bear_prob >= min_prob and bear_prob > bull_prob:
        signal = "SELL"
        reasons.append(f"Negative forecast ({pred_ret*100:+.2f}%) aligned with Bearish probability ({bear_prob*100:.1f}%)")
    else:
        signal = "HOLD"
        reasons.append("Signal below return/probability conviction threshold or conflicting regime probabilities")

    # Stop-loss & take-profit levels using ATR
    sl_dist = max(atr * sl_mult, price * 0.005)
    tp_dist = max(atr * tp_mult, price * 0.008)

    if signal == "BUY":
        stop_loss = max(0.01, price - sl_dist)
        take_profit = price + tp_dist
    elif signal == "SELL":
        stop_loss = price + sl_dist
        take_profit = max(0.01, price - tp_dist)
    else:
        stop_loss = max(0.01, price - sl_dist)
        take_profit = price + tp_dist

    # Volatility-adjusted position sizing
    if signal == "HOLD":
        position_size_pct = 0.0
    else:
        stop_pct = (sl_dist / max(price, 1e-8)) * 100.0
        base_size = (risk_per_trade / max(stop_pct, 0.25)) * 100.0
        vol_dampener = max(0.25, 1.0 - (risk_score / 125.0))
        position_size_pct = round(float(np.clip(base_size * vol_dampener, 1.0, max_exposure)), 2)

    risk_level = (
        "Low" if risk_score < 35 else ("Moderate" if risk_score < 60 else ("Elevated" if risk_score < 80 else "Extreme"))
    )

    return {
        "signal": signal,
        "paper_trading_only": True,
        "entry_price": round(price, 4),
        "stop_loss": round(stop_loss, 4),
        "take_profit": round(take_profit, 4),
        "position_size_pct": position_size_pct,
        "risk_reward_ratio": round(tp_dist / max(sl_dist, 1e-8), 2),
        "predicted_return_pct": round(pred_ret * 100.0, 4),
        "regime": prediction["regime"],
        "risk_score": round(risk_score, 2),
        "risk_level": risk_level,
        "rationale": "; ".join(reasons),
    }
