"""
Chronological out-of-sample historical backtesting engine.

Uses ONLY out-of-sample predictions from a saved trained model checkpoint,
realistic transaction fees, slippage, ATR-based stop-loss/take-profit,
volatility-adjusted position sizing, and maximum drawdown protection.
Never optimizes trading thresholds on the test period.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from app.config import TIMEFRAME_MS, get_device
from app.features.indicators import compute_all_indicators, get_valid_model_dataframe
from app.prediction.predictor import load_model_bundle
from app.preprocessing.pipeline import chronological_split_indices, clean_ohlcv_dataframe
from app.trading.engine import generate_trading_signal
from app.training.targets import REGIME_LABELS


@dataclass
class BacktestConfig:
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    model_key: str = "hybrid_lstm"
    initial_capital: float = 10000.0
    fee_rate: float = 0.001        # 0.1% Binance spot fee
    slippage_rate: float = 0.0005  # 0.05% realistic slippage
    position_size_pct: float = 20.0
    start_time_ms: Optional[int] = None
    end_time_ms: Optional[int] = None
    out_of_sample_only: bool = True


def _annualization_factor(timeframe: str) -> float:
    ms = TIMEFRAME_MS.get(timeframe, TIMEFRAME_MS["1h"])
    periods_per_year = (365.0 * 24 * 60 * 60 * 1000) / ms
    return math.sqrt(periods_per_year)


def run_historical_backtest(
    raw_df: pd.DataFrame,
    checkpoint_path: str,
    bt_cfg: BacktestConfig,
    trading_settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    model, scaler_suite, meta = load_model_bundle(checkpoint_path)
    device = get_device()
    settings = dict(trading_settings or {})
    settings["max_position_exposure_pct"] = bt_cfg.position_size_pct

    cleaned_df, _ = clean_ohlcv_dataframe(raw_df)
    ind_df = compute_all_indicators(cleaned_df)
    valid_df = get_valid_model_dataframe(ind_df)

    lookback = int(meta["lookback"])
    selected_features: List[str] = list(meta["selected_features"])
    if len(valid_df) < lookback + 40:
        raise ValueError(f"Insufficient candles for backtesting ({len(valid_df)}).")

    # Restrict strictly to chronological out-of-sample test segment unless date range given
    _, val_end = chronological_split_indices(len(valid_df), train_ratio=0.70, val_ratio=0.15)
    start_row = max(lookback, val_end) if bt_cfg.out_of_sample_only else lookback
    end_row = len(valid_df) - 1

    if bt_cfg.start_time_ms is not None:
        matches = valid_df.index[valid_df["open_time"] >= bt_cfg.start_time_ms].tolist()
        if matches:
            start_row = max(lookback, matches[0])
    if bt_cfg.end_time_ms is not None:
        matches = valid_df.index[valid_df["open_time"] <= bt_cfg.end_time_ms].tolist()
        if matches:
            end_row = min(end_row, matches[-1])

    if end_row - start_row < 10:
        start_row = max(lookback, len(valid_df) - 120)
        end_row = len(valid_df) - 1

    X_raw = valid_df[selected_features].values.astype(np.float64)
    X_scaled = scaler_suite.transform_X(X_raw)

    # Batch inference over the out-of-sample window
    seqs = [X_scaled[i - lookback + 1 : i + 1] for i in range(start_row, end_row)]
    batch_t = torch.tensor(np.asarray(seqs, dtype=np.float32)).to(device)
    with torch.no_grad():
        out = model(batch_t)

    pred_ret_sc = out["price_return"].cpu().numpy()
    pred_log_rets = np.clip(scaler_suite.inverse_transform_target(pred_ret_sc), -0.25, 0.25)
    reg_probs = torch.softmax(out["regime_logits"], dim=-1).cpu().numpy()
    risk_scores = np.clip(out["risk_score"].cpu().numpy() * 100.0, 0.0, 100.0)

    equity = float(bt_cfg.initial_capital)
    peak_equity = equity
    position = None  # dict: side, entry_price, qty, stop_loss, take_profit, entry_time, notional
    trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []
    period_returns: List[float] = []

    for k, row_idx in enumerate(range(start_row, end_row)):
        curr_row = valid_df.iloc[row_idx]
        next_row = valid_df.iloc[row_idx + 1]
        curr_price = float(curr_row["close"])
        curr_time = int(curr_row["open_time"])
        prev_equity = equity

        probs = reg_probs[k]
        pred_dict = {
            "current_price": curr_price,
            "predicted_log_return": float(pred_log_rets[k]),
            "bearish_prob": float(probs[0]),
            "sideways_prob": float(probs[1]),
            "bullish_prob": float(probs[2]),
            "regime": REGIME_LABELS[int(np.argmax(probs))],
            "risk_score": float(risk_scores[k]),
            "atr_14": float(curr_row["atr_14"]),
        }

        curr_dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
        sig = generate_trading_signal(pred_dict, settings=settings, current_drawdown_pct=curr_dd_pct)
        action = sig["signal"]

        # 1. Manage open position on next candle's OHLC (stop-loss, take-profit, or opposite signal)
        if position is not None:
            next_high = float(next_row["high"])
            next_low = float(next_row["low"])
            next_close = float(next_row["close"])
            exit_price = None
            exit_reason = None

            if position["side"] == "LONG":
                if next_low <= position["stop_loss"]:
                    exit_price = position["stop_loss"] * (1.0 - bt_cfg.slippage_rate)
                    exit_reason = "stop_loss"
                elif next_high >= position["take_profit"]:
                    exit_price = position["take_profit"] * (1.0 - bt_cfg.slippage_rate)
                    exit_reason = "take_profit"
                elif action == "SELL":
                    exit_price = next_close * (1.0 - bt_cfg.slippage_rate)
                    exit_reason = "signal_reversal"
            else:  # SHORT
                if next_high >= position["stop_loss"]:
                    exit_price = position["stop_loss"] * (1.0 + bt_cfg.slippage_rate)
                    exit_reason = "stop_loss"
                elif next_low <= position["take_profit"]:
                    exit_price = position["take_profit"] * (1.0 + bt_cfg.slippage_rate)
                    exit_reason = "take_profit"
                elif action == "BUY":
                    exit_price = next_close * (1.0 + bt_cfg.slippage_rate)
                    exit_reason = "signal_reversal"

            if exit_price is not None:
                qty = position["qty"]
                entry_p = position["entry_price"]
                gross_pnl = (exit_price - entry_p) * qty if position["side"] == "LONG" else (entry_p - exit_price) * qty
                exit_fee = abs(exit_price * qty) * bt_cfg.fee_rate
                net_pnl = gross_pnl - position["entry_fee"] - exit_fee
                ret_pct = (net_pnl / max(position["notional"], 1e-8)) * 100.0
                equity += net_pnl

                trades.append(
                    {
                        "side": position["side"],
                        "entry_time": position["entry_time"],
                        "exit_time": int(next_row["open_time"]),
                        "entry_price": round(entry_p, 4),
                        "exit_price": round(exit_price, 4),
                        "position_size_pct": position["position_size_pct"],
                        "notional": round(position["notional"], 2),
                        "pnl": round(net_pnl, 2),
                        "return_pct": round(ret_pct, 3),
                        "exit_reason": exit_reason,
                    }
                )
                position = None

        # 2. Open new position if flat and signal is BUY/SELL
        if position is None and action in ("BUY", "SELL") and sig["position_size_pct"] > 0:
            side = "LONG" if action == "BUY" else "SHORT"
            exec_price = curr_price * (1.0 + bt_cfg.slippage_rate) if side == "LONG" else curr_price * (1.0 - bt_cfg.slippage_rate)
            notional = equity * (sig["position_size_pct"] / 100.0)
            if notional > 10.0:
                qty = notional / exec_price
                entry_fee = notional * bt_cfg.fee_rate
                position = {
                    "side": side,
                    "entry_time": curr_time,
                    "entry_price": exec_price,
                    "qty": qty,
                    "notional": notional,
                    "entry_fee": entry_fee,
                    "stop_loss": sig["stop_loss"],
                    "take_profit": sig["take_profit"],
                    "position_size_pct": sig["position_size_pct"],
                }

        # Mark-to-market equity for equity curve
        mtm_equity = equity
        if position is not None:
            next_close = float(next_row["close"])
            unrealized = (
                (next_close - position["entry_price"]) * position["qty"]
                if position["side"] == "LONG"
                else (position["entry_price"] - next_close) * position["qty"]
            )
            mtm_equity = equity + unrealized - position["entry_fee"]

        peak_equity = max(peak_equity, mtm_equity)
        dd_pct = ((peak_equity - mtm_equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0

        step_ret = (mtm_equity - prev_equity) / max(prev_equity, 1e-8)
        period_returns.append(step_ret)
        equity_curve.append(
            {
                "open_time": int(next_row["open_time"]),
                "equity": round(mtm_equity, 2),
                "drawdown_pct": round(dd_pct, 3),
                "price": round(float(next_row["close"]), 4),
            }
        )

    # Close any remaining open position at final candle close
    if position is not None:
        final_row = valid_df.iloc[end_row]
        final_p = float(final_row["close"])
        qty = position["qty"]
        entry_p = position["entry_price"]
        gross_pnl = (final_p - entry_p) * qty if position["side"] == "LONG" else (entry_p - final_p) * qty
        exit_fee = abs(final_p * qty) * bt_cfg.fee_rate
        net_pnl = gross_pnl - position["entry_fee"] - exit_fee
        ret_pct = (net_pnl / max(position["notional"], 1e-8)) * 100.0
        equity += net_pnl
        trades.append(
            {
                "side": position["side"],
                "entry_time": position["entry_time"],
                "exit_time": int(final_row["open_time"]),
                "entry_price": round(entry_p, 4),
                "exit_price": round(final_p, 4),
                "position_size_pct": position["position_size_pct"],
                "notional": round(position["notional"], 2),
                "pnl": round(net_pnl, 2),
                "return_pct": round(ret_pct, 3),
                "exit_reason": "end_of_test",
            }
        )
        if equity_curve:
            equity_curve[-1]["equity"] = round(equity, 2)

    final_equity = equity
    net_profit = final_equity - bt_cfg.initial_capital
    total_return_pct = (net_profit / bt_cfg.initial_capital) * 100.0

    rets_arr = np.asarray(period_returns, dtype=np.float64)
    ann = _annualization_factor(bt_cfg.timeframe)
    mean_r = float(np.mean(rets_arr)) if len(rets_arr) else 0.0
    std_r = float(np.std(rets_arr)) if len(rets_arr) > 1 else 0.0
    sharpe = (mean_r / std_r * ann) if std_r > 1e-9 else 0.0

    downside = rets_arr[rets_arr < 0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = (mean_r / down_std * ann) if down_std > 1e-9 else 0.0

    max_dd = max((pt["drawdown_pct"] for pt in equity_curve), default=0.0)
    num_trades = len(trades)
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [abs(t["pnl"]) for t in trades if t["pnl"] <= 0]
    win_rate = (len(wins) / num_trades * 100.0) if num_trades > 0 else 0.0
    gross_profit = sum(wins)
    gross_loss = sum(losses)
    profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-9 else (gross_profit if gross_profit > 0 else 0.0)
    avg_trade_ret = float(np.mean([t["return_pct"] for t in trades])) if num_trades > 0 else 0.0

    # Buy & hold benchmark over exact same period for honest comparison
    bh_start = float(valid_df["close"].iloc[start_row])
    bh_end = float(valid_df["close"].iloc[end_row])
    buy_hold_return_pct = ((bh_end - bh_start) / bh_start) * 100.0 if bh_start > 0 else 0.0

    metrics = {
        "initial_capital": round(bt_cfg.initial_capital, 2),
        "final_equity": round(final_equity, 2),
        "net_profit": round(net_profit, 2),
        "total_return_pct": round(total_return_pct, 2),
        "buy_and_hold_return_pct": round(buy_hold_return_pct, 2),
        "sharpe_ratio": round(float(sharpe), 3),
        "sortino_ratio": round(float(sortino), 3),
        "max_drawdown_pct": round(float(max_dd), 2),
        "win_rate_pct": round(float(win_rate), 2),
        "profit_factor": round(float(profit_factor), 3),
        "num_trades": num_trades,
        "avg_trade_return_pct": round(avg_trade_ret, 3),
        "test_candles": int(end_row - start_row),
        "out_of_sample_only": bt_cfg.out_of_sample_only,
    }

    return {
        "symbol": bt_cfg.symbol,
        "timeframe": bt_cfg.timeframe,
        "model_key": bt_cfg.model_key,
        "initial_capital": bt_cfg.initial_capital,
        "fee_rate": bt_cfg.fee_rate,
        "slippage_rate": bt_cfg.slippage_rate,
        "metrics": metrics,
        "equity_curve": equity_curve,
        "trades": trades,
    }
