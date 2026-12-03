# LSTM Trade Transformer

### A Hybrid Transformer-LSTM-GRU Framework for Cryptocurrency Market Regime Classification, Price Movement Prediction, and Risk-Aware Algorithmic Trading

**Developed by Sathya D.**

---

## Overview

LSTM Trade Transformer is an AI-powered cryptocurrency market intelligence and algorithmic trading platform that combines deep learning, technical analysis, historical market data, and risk assessment to analyze cryptocurrency markets and generate predictive insights.

The platform integrates **LSTM, GRU, and Transformer architectures** to capture sequential market patterns, long-range temporal dependencies, and complex price movements.

It is designed to support multiple cryptocurrency assets, market timeframes, and prediction horizons through an integrated model training and prediction environment.

### Key Features

- **Hybrid Deep Learning:** LSTM, GRU, and Transformer-based architectures for cryptocurrency market analysis.
- **Six Model Architectures:** Standalone LSTM, GRU, Transformer, Hybrid Transformer-LSTM, Hybrid Transformer-GRU, and Three-Stream Transformer-LSTM-GRU.
- **Multi-Asset Analysis:** BTCUSDT, ETHUSDT, and BNBUSDT.
- **Multi-Timeframe Analysis:** 15-minute, 1-hour, 4-hour, and daily market data.
- **Multi-Horizon Forecasting:** 5-minute, 15-minute, and 30-minute prediction horizons.
- **Automated Model Training:** Historical data preparation, feature engineering, model training, validation, and checkpoint management.
- **Market Regime Classification:** Identify different market conditions using learned market patterns.
- **Risk Assessment:** Analyze volatility, predicted price movement, and market conditions.
- **Binance Integration:** Access cryptocurrency market data through Binance APIs.
- **Interactive Dashboard:** Monitor market information, predictions, model performance, and trading signals.

---

## Architecture

The platform uses a modular architecture consisting of a React frontend, FastAPI backend, historical data pipeline, deep learning models, and model registry.

### Deep Learning Architectures

| Model | Description |
|---|---|
| Standalone LSTM | Learns sequential dependencies in historical market data |
| Standalone GRU | Captures temporal patterns using gated recurrent units |
| Standalone Transformer | Learns long-range dependencies through self-attention |
| Hybrid Transformer-LSTM | Combines Transformer attention with LSTM sequence learning |
| Hybrid Transformer-GRU | Combines Transformer attention with GRU sequence learning |
| Three-Stream Transformer-LSTM-GRU | Combines three learning streams for complementary temporal representations |

### System Architecture

```text
             BINANCE MARKET DATA
                     |
                     v
           HISTORICAL DATA ENGINE
                     |
                     v
            DATA PREPROCESSING
                     |
                     v
            FEATURE ENGINEERING
                     |
                     v
             MODEL TRAINING
                     |
          +----------+----------+
          |          |          |
          v          v          v
        LSTM        GRU    TRANSFORMER
          |          |          |
          +----------+----------+
                     |
                     v
              HYBRID MODELS
                     |
                     v
           MODEL VALIDATION
                     |
                     v
              MODEL REGISTRY
                     |
                     v
             AI PREDICTION
                     |
          +----------+----------+
          |          |          |
          v          v          v
       FORECAST   REGIME      RISK
       OUTPUT   CLASSIFICATION ANALYSIS
          |          |          |
          +----------+----------+
                     |
                     v
             TRADING DASHBOARD
```

---

## Supported Assets and Timeframes

### Cryptocurrency Assets

| Symbol  | Cryptocurrency |
|---------|----------------|
| BTCUSDT |    Bitcoin     |
| ETHUSDT |    Ethereum    |
| BNBUSDT |      BNB       |

### Market Timeframes

| Timeframe | Description |
|-----------|-------------------|
| 15m | Short-term market analysis |
| 1h | Intraday market analysis |
| 4h | Medium-term market analysis |
| 1d | Long-term market analysis |

### Prediction Horizons

- 5 minutes
- 15 minutes
- 30 minutes

Prediction horizons and market candle timeframes are separate configuration parameters.

---

## Historical Data Management

The platform includes a historical data management pipeline designed to collect and prepare cryptocurrency market data for model training.

### Data Source

- Binance public market data.
- Binance historical archive: https://data.binance.vision/
- Official repository: https://github.com/binance/binance-public-data

### Data Processing Pipeline

1. Download historical OHLCV market data.
2. Validate timestamps and missing records.
3. Remove duplicate and invalid observations.
4. Prepare chronological datasets.
5. Calculate technical indicators.
6. Generate model input sequences.
7. Create future price movement targets.
8. Prepare training, validation, and testing datasets.

Historical coverage begins from the earliest available data for each asset. Data is not fabricated for periods before an asset was listed.

---

## Feature Engineering

The system can use market-derived features to represent price movements, volume behavior, momentum, and volatility.

| Feature Category | Indicators |
|---|---|
| Price | Open, High, Low, Close |
| Volume | Volume, Quote Volume, Trade Count |
| Moving Averages | EMA 9, EMA 21, EMA 50, EMA 200 |
| Trend | SMA 20, SMA 50 |
| Momentum | RSI, MACD, ROC |
| Volatility | ATR, Bollinger Bands, Rolling Volatility |
| Market Strength | ADX, Stochastic |
| Volume Analysis | OBV, VWAP, Taker Buy Volume Ratio |

Feature selection and preprocessing are performed before training. Scaling parameters are fitted using training data to reduce data leakage.

---

## Model Training and Validation

The Model Lab & Training Studio provides a centralized environment for managing model experiments and training configurations.

### Training Configurations

The platform supports:

- 6 deep learning architectures
- 3 cryptocurrency assets
- 4 market timeframes

This produces **72 possible model configurations**.

Training jobs can be executed sequentially to manage available CPU, GPU, and memory resources.

### Training Workflow

1. Select cryptocurrency asset.
2. Select model architecture.
3. Select market timeframe.
4. Load and validate historical data.
5. Generate technical features and sequences.
6. Configure model hyperparameters.
7. Train the model.
8. Evaluate validation performance.
9. Save the trained checkpoint.
10. Register the model for prediction.

### Validation Strategy

The training pipeline uses chronological data splitting rather than random shuffling.

| Dataset | Allocation |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The testing dataset is reserved for out-of-sample evaluation.

---

## AI Prediction Engine

The AI Prediction module uses trained model checkpoints to generate cryptocurrency price forecasts.

### Prediction Workflow

1. Select a cryptocurrency asset.
2. Select a trained model.
3. Select the market timeframe.
4. Select the prediction horizon.
5. Load the matching model checkpoint.
6. Prepare the latest completed market data.
7. Run model inference.
8. Display the predicted output and supporting market information.

The model registry associates checkpoints with their corresponding asset, architecture, market timeframe, feature configuration, and model version.

Only compatible, successfully loaded checkpoints should be used for inference.

---

## Market Intelligence and Risk Assessment

The platform is designed to provide additional market insights beyond price forecasting.

### Market Regime Classification

Analyze market behavior and identify conditions such as:

- Bullish market
- Bearish market
- Sideways market
- High-volatility market
- Low-volatility market

### Risk Assessment

Evaluate market conditions using:

- Historical volatility
- Predicted price movement
- Price momentum
- Trend strength
- Model prediction confidence

### Trading Signals

The platform can present analytical signals based on model predictions and market conditions.

These signals are intended for research and decision support. They do not guarantee profitable trades.

---

## Dashboard Modules

| Module | Function |
|---|---|
| Market Overview | View cryptocurrency market information |
| AI Prediction | Generate model-based price forecasts |
| Model Lab & Training Studio | Train, validate, and manage models |
| Market Regime | Analyze market conditions |
| Technical Analysis | Explore technical indicators |
| Trading Signals | Display model-driven analytical signals |
| Volatility & Risk | Evaluate volatility and market risk |
| Data Explorer | Inspect historical market data |
| Settings | Manage application configuration |

---

## Technology Stack

### Frontend

- React
- TypeScript
- Vite
- Tailwind CSS
- Charting and visualization libraries

### Backend

- Python
- FastAPI
- SQLite
- REST API

### Artificial Intelligence and Machine Learning

- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Technical analysis indicators

### Market Data

- Binance REST API
- Binance Public Data Archive

### Development Tools

- Visual Studio Code
- Git
- GitHub
- Windows 11

---

## Project Structure

```text
LSTM-Trade-Transformer/
│
├── TradeFormer-AI/
│   ├── backend/
│   ├── frontend/
│   ├── data/
│   │   └── historical/
│   │       └── binance_vision/
│   │
│   ├── docs/
│   ├── models/
│   │   └── registry/
│   │
│   ├── scripts/
│   ├── .env.example
│   ├── .gitignore
│   ├── README.md
│   ├── install.bat
│   └── run.bat
│
├── .gitignore
├── LICENSE
├── README.md
└── run_pipeline.py
```

Generated datasets, private configuration files, temporary outputs, and large model artifacts should be managed separately from source code.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sathyad262/LSTM-Trade-Transformer.git
```

### 2. Navigate to the Project

```bash
cd LSTM-Trade-Transformer
```

### 3. Install Dependencies

Run the installation script on Windows:

```bash
TradeFormer-AI\install.bat
```

Alternatively, install the backend and frontend dependencies according to their respective project configuration files.

### 4. Configure Environment Variables

Create a local `.env` file using `.env.example` as a reference.

Do not commit API secrets or private credentials.

### 5. Run the Application

```bash
TradeFormer-AI\run.bat
```

Follow the terminal instructions to access the frontend and backend services.

---

## Hardware and Performance

The application is designed to support development and experimentation on consumer hardware.

| Component | Development Configuration |
|---|---|
| Operating System | Windows 11 |
| Processor | Intel Core i5 |
| GPU | NVIDIA RTX 2050 |
| GPU Acceleration | CUDA, when supported by the installed PyTorch build |
| Memory | 8 GB RAM |

Training performance depends on dataset size, sequence length, batch size, model architecture, and available hardware resources.

---

## Evaluation Metrics

Model performance should be evaluated using appropriate forecasting and classification metrics.

| Metric | Purpose |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| MAPE | Mean Absolute Percentage Error |
| Directional Accuracy | Correctness of predicted price direction |
| Precision | Quality of positive classifications |
| Recall | Coverage of positive classifications |
| F1-Score | Balance between precision and recall |

Actual experimental results should be reported only after successful model evaluation on held-out data.

---

## Research and Project Objectives

The main objectives of LSTM Trade Transformer are:

1. Develop a hybrid deep learning framework for cryptocurrency market analysis.
2. Compare recurrent neural networks and Transformer-based architectures.
3. Explore combinations of LSTM, GRU, and Transformer models.
4. Support multi-asset and multi-timeframe analysis.
5. Implement automated historical data preparation and model training.
6. Generate multi-horizon price forecasts.
7. Integrate market regime classification and risk assessment.
8. Build an interactive platform for cryptocurrency market intelligence.

---

## Future Enhancements

- Advanced attention mechanisms for time-series forecasting.
- Market microstructure and order-book feature integration.
- Sentiment analysis using cryptocurrency news and social media.
- Improved market regime detection.
- Walk-forward model evaluation and automated retraining.
- Portfolio-level risk analysis.
- Paper trading and strategy backtesting.
- Model explainability using SHAP and feature importance.

---

## Disclaimer

LSTM Trade Transformer is an academic and research-oriented project. Its forecasts and trading signals are experimental outputs generated by machine learning models.

Cryptocurrency markets are highly volatile. Predictions are not guaranteed to be accurate, and the platform should not be considered financial advice or an automated guarantee of investment returns.

---

## License

This project is distributed under the MIT License. See the `LICENSE` file for details.

---

## Author

**Sathya D.**

GitHub: https://github.com/sathyad262

**LSTM Trade Transformer — Intelligent Market Insights. Hybrid Deep Learning. Risk-Aware Trading.**
