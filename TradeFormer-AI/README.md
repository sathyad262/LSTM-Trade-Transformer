# LSTM Trade Transformer

**A Hybrid Transformer-LSTM-GRU Framework for Cryptocurrency Market Regime Classification, Price Movement Prediction and Risk-Aware Algorithmic Trading**

---

## 1. Project Overview

**LSTM Trade Transformer** is a complete, end-to-end quantitative cryptocurrency research and paper-trading platform. It integrates live Binance spot market data, leak-free financial feature engineering, XGBoost + SHAP explainable feature selection, PACF-based adaptive lookback sizing, six PyTorch deep learning architectures with genuine Bidirectional Cross-Attention, Directional Volatility-Adjusted (DVA) multi-task learning, expanding-window walk-forward validation, risk-aware paper trading signals, chronological out-of-sample backtesting, and an institutional dark-mode React dashboard.

---

## 2. Problem Statement & Research Motivation

Cryptocurrency spot markets exhibit non-stationarity, volatility clustering, heavy-tailed shocks, and sharp regime shifts across intraday and daily horizons:

- **Recurrent networks (LSTM / GRU)** capture local sequential dynamics and short-horizon momentum well, but degrade over long context windows.
- **Transformers** model global self-attention dependencies across distant market regimes, but lack strong local sequential inductive biases on noisy financial series.
- **Standard MSE / MAE objectives** frequently collapse toward naive persistence forecasts (predicting ~0 return), yielding low error without actionable directional accuracy.

**Research Hypothesis:** Combining a Transformer Encoder stream and a Bidirectional Recurrent stream (LSTM or GRU) in parallel, fused through **Bidirectional Cross-Attention** and trained with a **Directional Volatility-Adjusted (DVA) Multi-Task Loss**, improves directional accuracy, regime classification, and risk-adjusted trading performance over standalone baselines.

---

## 3. Objectives

1. Collect historical (paginated) and live WebSocket Binance OHLCV data for `BTCUSDT`, `ETHUSDT`, and `SOLUSDT` across `15m`, `1h`, `4h`, and `1d` timeframes into SQLite with zero duplicate candles.
2. Engineer 20+ leak-free Trend, Momentum, Volatility, and Volume indicators and select high-value features strictly on training folds using XGBoost + SHAP (`TreeExplainer`).
3. Support both fixed lookback (`60` candles) and Box-Jenkins **PACF adaptive lookback** computed on squared log-returns.
4. Implement and benchmark **6 independent multi-task PyTorch architectures** (Models A–F) sharing four prediction heads (Price Movement, 3-Class Market Regime, Volatility Forecast, Composite Risk Score 0–100).
5. Enforce strict chronological splits, train-only scaler fitting, expanding-window walk-forward validation, and realistic paper-trading backtesting with fees, slippage, ATR stops, and drawdown protection.

---

## 4. System Architecture

```mermaid
flowchart TD
    A[Binance REST & WebSocket API] --> B[SQLite Storage - Duplicate-Free OHLCV]
    B --> C[Leak-Free Cleaning & Log-Returns]
    C --> D[Technical Indicator Engine: Trend, Momentum, Volatility, Volume]
    D --> E[XGBoost + SHAP Feature Selection - Train Fold Only]
    E --> F[Sliding Window + PACF Adaptive Lookback]
    F --> G[Parallel Hybrid Architecture: Transformer || BiLSTM / BiGRU]
    G --> H[Bidirectional / Tri-Modal Cross-Attention Fusion]
    H --> I[Multi-Task Heads: Price, Regime, Volatility, Risk]
    I --> J[Directional Volatility-Adjusted Multi-Task Loss]
    J --> K[Risk-Aware Paper Trading Signal Engine]
    K --> L[Chronological Out-of-Sample Backtesting Engine]
    L --> M[FastAPI REST + WebSocket API]
    M --> N[10-Page React + TradingView Institutional Dashboard]
```

See [docs/architecture.md](docs/architecture.md) and [docs/methodology.md](docs/methodology.md) for deep technical details.

---

## 5. Model Architectures (Models A–F)

| Code | Key | Architecture | Fusion Mechanism | Multi-Task Heads |
|------|-----|--------------|------------------|------------------|
| Model A | `lstm` | Standalone BiLSTM | None (Baseline) | Price, Regime, Volatility, Risk |
| Model B | `gru` | Standalone BiGRU | None (Baseline) | Price, Regime, Volatility, Risk |
| Model C | `transformer` | Standalone Causal Transformer | None (Baseline) | Price, Regime, Volatility, Risk |
| Model D | `hybrid_lstm` | Parallel Transformer + BiLSTM | Bidirectional Cross-Attention (`T<->L`) | Price, Regime, Volatility, Risk |
| Model E | `hybrid_gru` | Parallel Transformer + BiGRU | Bidirectional Cross-Attention (`T<->G`) | Price, Regime, Volatility, Risk |
| Model F | `hybrid_three_stream` | Three-Stream Transformer + BiLSTM + BiGRU | Tri-Modal Cross-Attention (Optional) | Price, Regime, Volatility, Risk |

All architectures are lightweight (`d_model=32`, `num_heads=4`, `hidden_size=16` per direction) to run smoothly on Windows 11 laptops with **NVIDIA RTX 2050 (4 GB VRAM)** or **CPU fallback** within **8 GB RAM**.

---

## 6. Technology Stack

- **Backend & AI:** Python 3.10/3.11, FastAPI, Uvicorn, PyTorch, NumPy, Pandas, Scikit-learn, XGBoost, SHAP, Statsmodels, Optuna, SQLite, WebSockets
- **Frontend:** React 18, Vite, TypeScript, Tailwind CSS, TradingView Lightweight Charts, Recharts, Lucide React, Axios, Framer Motion
- **Market Data:** Public Binance Spot REST API (`api.binance.com` / `data-api.binance.vision`) & Binance WebSocket streams (no API credentials required; includes clearly labelled offline sample-data mode if Binance is unreachable)

---

## 7. Quick Start (Windows 11)

See [docs/installation.md](docs/installation.md) for full instructions.

### Option A: Automated Batch Scripts
```bat
install.bat
python scripts\seed_and_train.py
run.bat
```

### Option B: Manual Launch
```powershell
# 1. Sync Binance historical data & train initial models
python scripts\seed_and_train.py

# 2. Start FastAPI Backend (Terminal 1)
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 3. Start React Dashboard (Terminal 2)
cd frontend
npm run dev
```

Open:
- **Dashboard:** `http://127.0.0.1:5173`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`

---

## 8. Evaluation Methodology & Verification

- **Strict Anti-Leakage:** Chronological 70% Train / 15% Validation / 15% Blind Test splits; scalers (`StandardScaler`, `RobustScaler`, `MinMaxScaler`), SHAP feature rankings, PACF lag bounds, and volatility quantile thresholds are fitted exclusively on training data.
- **Expanding-Window Walk-Forward Validation:** Re-fits preprocessing and SHAP feature selection on each expanding fold before evaluating the unseen future segment.
- **Completed-Candle Inference:** Only closed candles (`is_closed = 1`) are fed into inference models.
- **Safety:** Paper trading only — no live exchange credentials or order execution endpoints exist.

Run the automated test suite:
```powershell
cd backend
python -m pytest -v
```

---

## 9. Dashboard Pages

1. **Market Overview** — Live BTCUSDT/ETHUSDT/SOLUSDT cards, 24h metrics, TradingView candlestick chart, activity table.
2. **AI Prediction** — Next-candle forecast, entropy confidence vs. Softmax probability clarity, actual-vs-predicted chart, history log.
3. **Market Regime** — Bullish/Bearish/Sideways Softmax probabilities, probability evolution chart, regime distribution.
4. **Technical Analysis** — Toggleable SMA/EMA/Bollinger/VWAP/Volume overlays + RSI, MFI, MACD, and ATR sub-panels.
5. **Volatility & Risk** — 0–100 composite risk gauge, predicted vs. realized volatility, ATR, max drawdown, recommended position sizing.
6. **Trading Signals** — Rule-based BUY/SELL/HOLD paper signals with ATR Stop-Loss, Take-Profit, R:R, rationale, and audit log.
7. **Model Lab** — All 6 models, hyperparameter & PACF/Walk-Forward/Optuna controls, live epoch/RAM/GPU telemetry, loss curves, model comparison benchmarks.
8. **Backtesting** — Out-of-sample simulation with fees, slippage, equity curve, Sharpe/Sortino/MDD/Profit Factor, and trade table.
9. **Data Explorer** — Interactive XGBoost+SHAP importance chart, correlation heatmap, dataset statistics, OHLCV preview, CSV export.
10. **Settings** — Risk limits, signal thresholds, live Binance REST/WS diagnostics, and compute hardware status.

---

## 10. Future Enhancements

- Order-book microstructure imbalance (L2 depth) and funding-rate features for perpetual futures.
- Multi-horizon quantile forecasting (conformal prediction intervals).
- Portfolio-level multi-asset risk parity allocation across BTC, ETH, and SOL.
