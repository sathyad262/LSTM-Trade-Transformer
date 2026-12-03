# System & Neural Architecture — LSTM Trade Transformer

## 1. Hybrid Neural Architectures

### Model D (Transformer-LSTM) & Model E (Transformer-GRU)
```
Input Sequence (B, T, F)
  └─> Linear Projection (F -> d_model=32)
  └─> Sinusoidal Positional Encoding + Dropout(0.2)
        ├── Global Stream: Causal Multi-Head Self-Attention (4 heads) + FFN + LayerNorm
        └── Local Stream:  2-Layer Bidirectional LSTM or GRU (hidden=16/dir -> 32) + Residual + LayerNorm
              │
              ▼
  Bidirectional Cross-Attention Fusion
    • T -> R: MultiHeadAttention(Q=Recurrent, K=Transformer, V=Transformer) + Residual + LayerNorm
    • R -> T: MultiHeadAttention(Q=Transformer, K=Recurrent, V=Recurrent) + Residual + LayerNorm
    • Concat([T->R, R->T]) -> Linear(64 -> 32) -> GELU -> LayerNorm -> Dropout
              │
              ▼
  Temporal Pooling (0.7 * Last Step + 0.3 * Mean Pool)
              │
              ├── Head 1: Price Return Regressor (Linear -> 1)
              ├── Head 2: Market Regime Classifier (Linear -> 3 Softmax classes)
              ├── Head 3: Volatility Class (3) + Continuous Volatility (Softplus)
              └── Head 4: Composite Risk Score (Sigmoid -> 0..100)
```

### Model F (Three-Stream Experimental Hybrid)
Runs Transformer, BiLSTM, and BiGRU streams in parallel and applies **Tri-Modal Cross-Attention** where each stream attends over the sequence concatenation of the other two streams before gated fusion into `d_model`.

## 2. Backend Module Boundaries
- `app/data/` — Paginated Binance REST client + WebSocket stream manager (`api.binance.com` with `data-api.binance.vision` fallback and labelled offline sample fallback).
- `app/database/` — WAL-mode SQLite database with `UNIQUE(symbol, timeframe, open_time)` candle deduplication.
- `app/preprocessing/` & `app/features/` — Leak-free cleaning, 22 technical indicators, train-only scalers, PACF, and XGBoost+SHAP selector.
- `app/models/`, `app/losses/`, `app/training/` — 6 PyTorch architectures, DVA multi-task loss, background trainer with live telemetry, and expanding walk-forward engine.
- `app/prediction/`, `app/risk/`, `app/trading/`, `app/backtesting/` — Completed-candle inference, empirical+neural risk estimation, paper-only signal rules, and out-of-sample backtester.
- `app/api/` — Validated FastAPI REST endpoints + `/ws/market` WebSocket broadcaster.

## 3. Frontend Architecture
- Vite + React 18 + TypeScript + Tailwind CSS dark-mode terminal.
- TradingView `lightweight-charts` for candlesticks, moving averages, Bollinger Bands, VWAP, and volume.
- `recharts` for actual-vs-predicted curves, regime probability areas, SHAP bar charts, loss curves, and backtest equity curves.
- Live WebSocket hook (`useMarketWebSocket`) updating spot ticker prices with automatic reconnect.
