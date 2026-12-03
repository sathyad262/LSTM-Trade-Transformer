"""
Comprehensive Leak-Free Feature Engineering & Multi-Horizon Target Pipeline
for Automated 72-Configuration Model Training (BTCUSDT / ETHUSDT / BNBUSDT × 15m / 1h / 4h / 1d).

Features (35 total):
  Price:      open, high, low, close, candle_body, upper_wick, lower_wick, log_return
  Indicators: rsi_14, macd, macd_signal, macd_hist, ema_9_dist, ema_21_dist, ema_50_dist,
              ema_200_dist, sma_20_dist, sma_50_dist, bb_upper_dist, bb_lower_dist,
              atr_14, adx_14, stoch_k, roc_12, obv_pct_change, vwap_dist
  Volume:     volume, quote_volume, volume_change_pct, num_trades, taker_buy_ratio
  Volatility: rolling_std_20, realized_vol_20, atr_pct, bb_width

Targets:
  - Next-candle log return (for selected market timeframe) + 3-class Regime + Volatility + Risk
  - True 5-minute, 15-minute, and 30-minute cumulative log returns from completed candle close,
    derived directly from canonical 1-minute close prices (independent of market timeframe!)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler


AUTOMATED_FEATURE_COLUMNS: List[str] = [
    # Price (8)
    "open",
    "high",
    "low",
    "close",
    "candle_body",
    "upper_wick",
    "lower_wick",
    "log_return",
    # Technical Indicators (18)
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "ema_9_dist",
    "ema_21_dist",
    "ema_50_dist",
    "ema_200_dist",
    "sma_20_dist",
    "sma_50_dist",
    "bb_upper_dist",
    "bb_lower_dist",
    "atr_14",
    "adx_14",
    "stoch_k",
    "roc_12",
    "obv_pct_change",
    "vwap_dist",
    # Volume (5)
    "volume",
    "quote_volume",
    "volume_change_pct",
    "num_trades",
    "taker_buy_ratio",
    # Volatility (4)
    "rolling_std_20",
    "realized_vol_20",
    "atr_pct",
    "bb_width",
]


def _compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean().fillna(20.0)


def compute_automated_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly causal 35-feature engineering pipeline.
    Handles missing values, removes duplicates, sorts chronologically, validates OHLCV.
    """
    if df.empty:
        raise ValueError("Input OHLCV DataFrame is empty.")

    out = df.copy()
    out = out.sort_values("open_time", ascending=True).drop_duplicates(subset=["open_time"], keep="last")
    if "is_closed" in out.columns:
        out = out[out["is_closed"] == 1].copy()

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if "quote_volume" not in out.columns:
        out["quote_volume"] = out["close"] * out["volume"]
    else:
        out["quote_volume"] = pd.to_numeric(out["quote_volume"], errors="coerce").fillna(out["close"] * out["volume"])

    if "num_trades" not in out.columns:
        out["num_trades"] = 0.0
    else:
        out["num_trades"] = pd.to_numeric(out["num_trades"], errors="coerce").fillna(0.0)

    if "taker_buy_base_vol" in out.columns:
        tbv = pd.to_numeric(out["taker_buy_base_vol"], errors="coerce").fillna(0.0)
        out["taker_buy_ratio"] = (tbv / out["volume"].replace(0, np.nan)).fillna(0.5).clip(0.0, 1.0)
    else:
        # Neutral fallback when REST kline subset lacks taker buy volume
        out["taker_buy_ratio"] = np.where(out["close"] >= out["open"], 0.55, 0.45)

    valid = (
        (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
        & (out["high"] >= out["low"])
        & (out["volume"] >= 0)
    )
    out = out.loc[valid].dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)

    open_ = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    volume = out["volume"].astype(float)

    # Price geometry & returns
    out["candle_body"] = (close - open_) / open_.replace(0, np.nan)
    out["upper_wick"] = (high - np.maximum(open_, close)) / close.replace(0, np.nan)
    out["lower_wick"] = (np.minimum(open_, close) - low) / close.replace(0, np.nan)
    out["log_return"] = np.log(close / close.shift(1))

    # Moving averages
    sma_20 = close.rolling(20, min_periods=20).mean()
    sma_50 = close.rolling(50, min_periods=50).mean()
    ema_9 = close.ewm(span=9, adjust=False, min_periods=9).mean()
    ema_21 = close.ewm(span=21, adjust=False, min_periods=21).mean()
    ema_50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
    ema_200 = close.ewm(span=200, adjust=False, min_periods=200).mean()

    out["sma_20_dist"] = (close - sma_20) / sma_20.replace(0, np.nan)
    out["sma_50_dist"] = (close - sma_50) / sma_50.replace(0, np.nan)
    out["ema_9_dist"] = (close - ema_9) / ema_9.replace(0, np.nan)
    out["ema_21_dist"] = (close - ema_21) / ema_21.replace(0, np.nan)
    out["ema_50_dist"] = (close - ema_50) / ema_50.replace(0, np.nan)
    out["ema_200_dist"] = (close - ema_200) / ema_200.replace(0, np.nan)

    # RSI 14
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Bollinger Bands (20, 2)
    bb_std = close.rolling(20, min_periods=20).std()
    bb_upper = sma_20 + 2.0 * bb_std
    bb_lower = sma_20 - 2.0 * bb_std
    out["bb_upper_dist"] = (bb_upper - close) / close.replace(0, np.nan)
    out["bb_lower_dist"] = (close - bb_lower) / close.replace(0, np.nan)
    out["bb_width"] = (bb_upper - bb_lower) / sma_20.replace(0, np.nan)

    # ATR 14 & ATR %
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    out["atr_pct"] = out["atr_14"] / close.replace(0, np.nan)

    # ADX 14
    out["adx_14"] = _compute_adx(high, low, close, length=14)

    # Stochastic Oscillator %K (14)
    low_14 = low.rolling(14, min_periods=14).min()
    high_14 = high.rolling(14, min_periods=14).max()
    out["stoch_k"] = (100.0 * (close - low_14) / (high_14 - low_14).replace(0, np.nan)).fillna(50.0)

    # Rate of Change (12)
    out["roc_12"] = ((close - close.shift(12)) / close.shift(12).replace(0, np.nan)).clip(-1.0, 1.0)

    # OBV & VWAP
    direction = np.sign(close.diff()).fillna(0.0)
    obv = (direction * volume).cumsum()
    out["obv_pct_change"] = (obv.diff() / (obv.abs().rolling(20, min_periods=1).mean() + 1.0)).clip(-5.0, 5.0)

    tp = (high + low + close) / 3.0
    tpv = tp * volume
    day_grp = pd.to_datetime(out["open_time"], unit="ms", utc=True).dt.normalize()
    vwap = (tpv.groupby(day_grp).cumsum() / volume.groupby(day_grp).cumsum().replace(0, np.nan)).fillna(tp)
    out["vwap_dist"] = (close - vwap) / vwap.replace(0, np.nan)

    # Volume change
    out["volume_change_pct"] = volume.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5.0, 5.0)

    # Volatility: Rolling std & Realized volatility (RMS of log returns over 20 bars)
    out["rolling_std_20"] = out["log_return"].rolling(20, min_periods=20).std()
    out["realized_vol_20"] = np.sqrt((out["log_return"] ** 2).rolling(20, min_periods=20).mean())

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out = out.dropna(subset=AUTOMATED_FEATURE_COLUMNS).reset_index(drop=True)
    return out


def attach_multi_horizon_and_task_targets(
    feat_df: pd.DataFrame,
    df_1m_closes: Optional[pd.DataFrame],
    train_end_idx: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build all targets strictly without look-ahead into features:
      - Next-candle log return (for the market timeframe)
      - 3-class Market Regime (0=Bearish, 1=Sideways, 2=Bullish)
      - Volatility (3-class + continuous) and Risk (0..1)
      - Exact future +5m, +15m, +30m cumulative log returns aligned to completed candle close
        via canonical 1-minute closes (independent of market timeframe!).
    """
    out = feat_df.copy().reset_index(drop=True)
    close = out["close"].astype(float)

    # 1. Next-candle log return on the market timeframe
    next_ret = np.log(close.shift(-1) / close)
    out["target_next_log_return"] = next_ret

    # 2. Regime, volatility, risk (quantiles strictly fitted on [:train_end_idx])
    train_rets = next_ret.iloc[: max(50, train_end_idx)].dropna()
    neutral_thr = float(max(0.0005, 0.35 * float(train_rets.std())))
    regime = np.ones(len(out), dtype=np.int64)
    regime[next_ret > neutral_thr] = 2
    regime[next_ret < -neutral_thr] = 0
    out["target_regime"] = regime

    future_rv = np.sqrt((next_ret ** 2).iloc[::-1].rolling(5, min_periods=1).mean().iloc[::-1]).fillna(0.0)
    out["target_vol_cont"] = future_rv
    train_rv = future_rv.iloc[: max(50, train_end_idx)]
    q_low = float(train_rv.quantile(0.33))
    q_high = max(float(train_rv.quantile(0.67)), q_low + 1e-4)
    vol_cls = np.ones(len(out), dtype=np.int64)
    vol_cls[future_rv <= q_low] = 0
    vol_cls[future_rv >= q_high] = 2
    out["target_vol_class"] = vol_cls

    raw_vp = 0.5 * out["atr_pct"].astype(float) + 0.5 * out["rolling_std_20"].astype(float)
    vp_tr = raw_vp.iloc[: max(50, train_end_idx)]
    p05, p95 = float(vp_tr.quantile(0.05)), float(vp_tr.quantile(0.95))
    denom = max(p95 - p05, 1e-6)
    vp_norm = np.clip((raw_vp - p05) / denom, 0.0, 1.0).fillna(0.5)
    out["vol_proxy_norm"] = vp_norm

    rv_norm = np.clip((future_rv - p05) / denom, 0.0, 1.0)
    downside = np.clip((-next_ret) / max(float(train_rets.std()) * 2.5, 1e-5), 0.0, 1.0).fillna(0.0)
    regime_stress = np.where(regime == 0, 0.85, np.where(regime == 1, 0.45, 0.25))
    out["target_risk_01"] = np.clip(0.35 * vp_norm + 0.35 * rv_norm + 0.20 * downside + 0.10 * regime_stress, 0.0, 1.0).fillna(0.5)

    # 3. Exact 5m / 15m / 30m cumulative log returns from completed candle close via canonical 1m closes
    horizon_source = "canonical_1m_exact"
    if df_1m_closes is not None and not df_1m_closes.empty:
        c1m = df_1m_closes[["open_time", "close"]].sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
        # Round candle close_time up to the next minute boundary
        close_ms = (
            out["close_time"].astype(np.int64)
            if "close_time" in out.columns
            else out["open_time"].astype(np.int64) + 60_000
        )
        base_min_ms = ((close_ms + 1000) // 60_000) * 60_000

        for h_min in (5, 15, 30):
            lookup = pd.DataFrame({"target_ms": base_min_ms + h_min * 60_000, "_row_id": np.arange(len(out))})
            merged = pd.merge_asof(
                lookup.sort_values("target_ms"),
                c1m.rename(columns={"open_time": "target_ms", "close": f"future_c_{h_min}"}),
                on="target_ms",
                direction="backward",
                tolerance=180_000,  # within 3 minutes tolerance for minor exchange maintenance gaps
            ).sort_values("_row_id")
            fut_c = merged[f"future_c_{h_min}"].values
            out[f"target_r_{h_min}"] = np.log(fut_c / close.values)
    else:
        # Fallback ONLY for synthetic unit tests that pass a standalone timeframe DataFrame without 1m data
        horizon_source = "timeframe_proxy_unit_test"
        out["target_r_5"] = next_ret * 0.35
        out["target_r_15"] = next_ret
        out["target_r_30"] = np.log(close.shift(-2) / close)

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out = out.dropna(subset=["target_next_log_return", "target_r_5", "target_r_15", "target_r_30"]).reset_index(drop=True)

    meta = {
        "neutral_return_threshold": round(neutral_thr, 6),
        "vol_q_low": round(q_low, 6),
        "vol_q_high": round(q_high, 6),
        "horizon_target_source": horizon_source,
    }
    return out, meta


class AutomatedScalerBundle:
    """Train-only feature & target scaler bundle persisted with every verified checkpoint."""

    def __init__(self, feature_names: List[str] = None):
        self.feature_names = list(feature_names or AUTOMATED_FEATURE_COLUMNS)
        self.feature_scaler = RobustScaler()
        self.next_ret_scaler = StandardScaler()
        self.horizon_mean: Optional[np.ndarray] = None
        self.horizon_std: Optional[np.ndarray] = None
        self.is_fitted = False

    def fit(self, X_train: np.ndarray, y_next_train: np.ndarray, y_horizons_train: np.ndarray) -> "AutomatedScalerBundle":
        X_arr = np.asarray(X_train, dtype=np.float64)
        if X_arr.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {X_arr.shape[1]}")
        self.feature_scaler.fit(X_arr)
        self.next_ret_scaler.fit(np.asarray(y_next_train, dtype=np.float64).reshape(-1, 1))
        yh = np.asarray(y_horizons_train, dtype=np.float64)
        self.horizon_mean = np.mean(yh, axis=0)
        self.horizon_std = np.maximum(np.std(yh, axis=0), 1e-6)
        self.is_fitted = True
        return self

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("AutomatedScalerBundle must be fitted on training data before transform.")
        arr = np.asarray(X, dtype=np.float64)
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(f"Feature schema mismatch: expected {len(self.feature_names)}, got {arr.shape[1]}")
        sc = self.feature_scaler.transform(arr)
        return np.clip(np.nan_to_num(sc, nan=0.0, posinf=8.0, neginf=-8.0), -10.0, 10.0).astype(np.float32)

    def transform_next_return(self, y: np.ndarray) -> np.ndarray:
        return self.next_ret_scaler.transform(np.asarray(y, dtype=np.float64).reshape(-1, 1)).flatten().astype(np.float32)

    def inverse_next_return(self, y_sc: np.ndarray) -> np.ndarray:
        return self.next_ret_scaler.inverse_transform(np.asarray(y_sc, dtype=np.float64).reshape(-1, 1)).flatten()

    def transform_horizons(self, y_h: np.ndarray) -> np.ndarray:
        return ((np.asarray(y_h, dtype=np.float64) - self.horizon_mean) / self.horizon_std).astype(np.float32)

    def inverse_horizons(self, y_h_sc: np.ndarray) -> np.ndarray:
        return np.asarray(y_h_sc, dtype=np.float64) * self.horizon_std + self.horizon_mean
