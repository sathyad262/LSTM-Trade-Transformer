# Research Methodology — LSTM Trade Transformer

## 1. Financial Data & Stationarity
Raw OHLCV spot candles (`open`, `high`, `low`, `close`, `volume`, `quote_volume`, `num_trades`) are sorted chronologically, deduplicated on `(symbol, timeframe, open_time)`, and filtered for invalid prices or negative volumes. Target returns are computed via log-returns:

$$r(t) = \ln\left(\frac{P(t)}{P(t-1)}\right)$$

Next-candle price reconstruction from predicted log-return $\hat{r}_{t+1}$:

$$\hat{P}(t+1) = P(t)\cdot\exp(\hat{r}_{t+1})$$

## 2. Leak-Free Preprocessing & Feature Selection
- **Chronological Splitting:** Data is partitioned strictly in time (70% train / 15% validation / 15% test). Random shuffling prior to splitting is forbidden.
- **Hybrid Scaling Protocol (Train-Only Fit):**
  - `StandardScaler` for stationary return & moving-average distance features.
  - `RobustScaler` for heavy-tailed volatility, MACD, and volume features.
  - `MinMaxScaler(-1, 1)` for bounded oscillators (RSI, Stochastic, MFI).
- **XGBoost + SHAP Feature Selection:** Within each training split (and within each walk-forward fold), an `XGBRegressor` is fit to predict $r_{t+1}$, and `shap.TreeExplainer` ranks features by mean absolute SHAP value.

## 3. Adaptive PACF Sequence Length
Squared log-returns $r(t)^2$ serve as a volatility-clustering proxy. The Partial Autocorrelation Function (PACF) is computed on the training slice only; the last lag exceeding the 95% confidence bound $1.96/\sqrt{N}$ (clamped to `[16, 90]`) defines the adaptive sequence length, directly comparable against a fixed 60-candle baseline.

## 4. Directional Volatility-Adjusted (DVA) & Multi-Task Loss
To avoid naive zero-return collapse, the price head uses:

$$\mathcal{L}_{\text{DVA}} = \mathcal{L}_{\text{Huber}}(e;\delta) + \lambda_t \cdot \text{mean}\left(\max(0, -\hat{r}\cdot\text{sign}(r))\right)$$

where $\lambda_t = \lambda_{\text{base}} + v_t\cdot(\lambda_{\max} - \lambda_{\text{base}})$ scales dynamically using normalized crypto **ATR% + 20-bar realized volatility** (never mislabelled as equity VIX).

The joint multi-task loss combines all four heads:

$$\mathcal{L}_{\text{total}} = \alpha\mathcal{L}_{\text{price}} + \beta\mathcal{L}_{\text{regime}} + \gamma\mathcal{L}_{\text{volatility}} + \eta\mathcal{L}_{\text{risk}}$$

## 5. Expanding-Window Walk-Forward Validation
Expanding-window validation trains on historical segment `[0..T_k]`, refits scalers and SHAP feature selection on each fold, evaluates strictly on `[T_k..T_{k+1}]`, and aggregates RMSE, MAE, MDA, and Regime Accuracy across folds.
