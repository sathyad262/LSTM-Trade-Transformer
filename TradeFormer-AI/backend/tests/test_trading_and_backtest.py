"""Unit tests for risk analysis, trading signal rules, prediction inference, and backtesting."""

import pandas as pd

from app.backtesting.engine import BacktestConfig, run_historical_backtest
from app.data.binance_client import BinanceDataClient
from app.prediction.predictor import run_inference_on_candles
from app.risk.analyzer import analyze_market_risk
from app.trading.engine import generate_trading_signal
from app.training.trainer import TrainingConfig, train_and_evaluate_model


def test_trading_signal_rules_and_risk_guardrails():
    base_pred = {
        "current_price": 65000.0,
        "predicted_log_return": 0.008,
        "bullish_prob": 0.65,
        "bearish_prob": 0.15,
        "sideways_prob": 0.20,
        "regime": "Bullish",
        "risk_score": 40.0,
        "atr_14": 600.0,
    }
    buy_sig = generate_trading_signal(base_pred)
    assert buy_sig["signal"] == "BUY"
    assert buy_sig["stop_loss"] < buy_sig["entry_price"] < buy_sig["take_profit"]
    assert buy_sig["position_size_pct"] > 0
    assert buy_sig["paper_trading_only"] is True

    # Excessive risk forces HOLD
    high_risk = {**base_pred, "risk_score": 88.0}
    hold_sig = generate_trading_signal(high_risk)
    assert hold_sig["signal"] == "HOLD"
    assert hold_sig["position_size_pct"] == 0.0

    # Bearish alignment triggers SELL
    bear_pred = {
        **base_pred,
        "predicted_log_return": -0.009,
        "bullish_prob": 0.12,
        "bearish_prob": 0.71,
        "regime": "Bearish",
    }
    sell_sig = generate_trading_signal(bear_pred)
    assert sell_sig["signal"] == "SELL"
    assert sell_sig["take_profit"] < sell_sig["entry_price"] < sell_sig["stop_loss"]


def test_prediction_risk_and_backtest_integration():
    raw = pd.DataFrame(BinanceDataClient._generate_labelled_sample_data("SOLUSDT", "1h", count=520))
    cfg = TrainingConfig(
        symbol="SOLUSDT",
        timeframe="1h",
        model_key="hybrid_gru",
        epochs=4,
        patience=3,
        lookback=20,
        use_pacf_lookback=False,
    )
    train_res = train_and_evaluate_model(raw, cfg)

    pred = run_inference_on_candles(raw, train_res["checkpoint_path"], eval_window=40)
    assert pred["predicted_price"] > 0
    assert len(pred["actual_vs_predicted"]) == 40
    assert 0.0 <= pred["risk_score"] <= 100.0

    risk = analyze_market_risk(raw, model_prediction=pred)
    assert 0.0 <= risk["risk_score"] <= 100.0
    assert risk["recommended_position_size_pct"] > 0

    bt = run_historical_backtest(
        raw,
        train_res["checkpoint_path"],
        BacktestConfig(symbol="SOLUSDT", timeframe="1h", model_key="hybrid_gru", initial_capital=10000.0),
    )
    assert bt["metrics"]["initial_capital"] == 10000.0
    assert len(bt["equity_curve"]) > 10
    assert "sharpe_ratio" in bt["metrics"]
    assert "max_drawdown_pct" in bt["metrics"]
