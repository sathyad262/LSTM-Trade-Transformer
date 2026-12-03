"""
Modular Technical Indicator Engine (zero look-ahead leakage).

Calculates all required indicators:
  Trend:      SMA 20, SMA 50, EMA 9, EMA 21, EMA 50, EMA 200
  Momentum:   RSI 14, MACD, MACD Signal, MACD Histogram, Stochastic Oscillator (%K, %D)
  Volatility: ATR 14, Bollinger Upper, Bollinger Lower, Bollinger Band Width, Rolling Std
  Volume:     OBV, VWAP, MFI 14, Volume Moving Average, Volume Change Percentage
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


MODEL_FEATURE_COLUMNS: List[str] = [
    "log_return",
    "hl_spread_pct",
    "oc_change_pct",
    "sma_20_dist",
    "sma_50_dist",
    "ema_9_dist",
    "ema_21_dist",
    "ema_50_dist",
    "ema_200_dist",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "stoch_k",
    "stoch_d",
    "atr_pct",
    "bb_upper_dist",
    "bb_lower_dist",
    "bb_width",
    "rolling_std_20",
    "obv_pct_change",
    "vwap_dist",
    "mfi_14",
    "volume_ma_ratio",
    "volume_change_pct",
]


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all Trend, Momentum, Volatility, and Volume indicators strictly from past/current bars.
    Returns a new DataFrame with raw indicator columns (for charting) AND stationarized ML feature columns.
    """
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    open_ = out["open"].astype(float)
    volume = out["volume"].astype(float)

    # Base returns & candlestick geometry
    out["log_return"] = np.log(close / close.shift(1))
    out["hl_spread_pct"] = (high - low) / close.replace(0, np.nan)
    out["oc_change_pct"] = (close - open_) / open_.replace(0, np.nan)

    # ---- TREND ----
    out["sma_20"] = _sma(close, 20)
    out["sma_50"] = _sma(close, 50)
    out["ema_9"] = _ema(close, 9)
    out["ema_21"] = _ema(close, 21)
    out["ema_50"] = _ema(close, 50)
    out["ema_200"] = _ema(close, 200)

    # Stationarized distance-from-MA features for deep learning
    out["sma_20_dist"] = (close - out["sma_20"]) / out["sma_20"].replace(0, np.nan)
    out["sma_50_dist"] = (close - out["sma_50"]) / out["sma_50"].replace(0, np.nan)
    out["ema_9_dist"] = (close - out["ema_9"]) / out["ema_9"].replace(0, np.nan)
    out["ema_21_dist"] = (close - out["ema_21"]) / out["ema_21"].replace(0, np.nan)
    out["ema_50_dist"] = (close - out["ema_50"]) / out["ema_50"].replace(0, np.nan)
    out["ema_200_dist"] = (close - out["ema_200"]) / out["ema_200"].replace(0, np.nan)

    # ---- MOMENTUM ----
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    ema12 = _ema(close, 12)
    ema26 = _ema(close, 26)
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    low_14 = low.rolling(14, min_periods=14).min()
    high_14 = high.rolling(14, min_periods=14).max()
    out["stoch_k"] = 100.0 * (close - low_14) / (high_14 - low_14).replace(0, np.nan)
    out["stoch_d"] = out["stoch_k"].rolling(3, min_periods=3).mean()

    # ---- VOLATILITY ----
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    out["atr_pct"] = out["atr_14"] / close.replace(0, np.nan)

    bb_mid = out["sma_20"]
    bb_std = close.rolling(20, min_periods=20).std()
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0, np.nan)
    out["bb_upper_dist"] = (out["bb_upper"] - close) / close.replace(0, np.nan)
    out["bb_lower_dist"] = (close - out["bb_lower"]) / close.replace(0, np.nan)
    out["rolling_std_20"] = out["log_return"].rolling(20, min_periods=20).std()

    # ---- VOLUME ----
    direction = np.sign(close.diff()).fillna(0.0)
    out["obv"] = (direction * volume).cumsum()
    out["obv_pct_change"] = out["obv"].diff() / (out["obv"].abs().rolling(20, min_periods=1).mean() + 1.0)

    typical_price = (high + low + close) / 3.0
    tpv = typical_price * volume
    if "timestamp" in out.columns:
        day_group = pd.to_datetime(out["timestamp"], utc=True).dt.normalize()
    elif "open_time" in out.columns:
        day_group = pd.to_datetime(out["open_time"], unit="ms", utc=True).dt.normalize()
    else:
        day_group = pd.Series(np.arange(len(out)) // 24, index=out.index)
    cum_tpv = tpv.groupby(day_group).cumsum()
    cum_vol = volume.groupby(day_group).cumsum().replace(0, np.nan)
    out["vwap"] = (cum_tpv / cum_vol).fillna(typical_price)
    out["vwap_dist"] = (close - out["vwap"]) / out["vwap"].replace(0, np.nan)

    raw_mf = typical_price * volume
    tp_diff = typical_price.diff()
    pos_mf = raw_mf.where(tp_diff > 0, 0.0).rolling(14, min_periods=14).sum()
    neg_mf = raw_mf.where(tp_diff < 0, 0.0).rolling(14, min_periods=14).sum()
    mfr = pos_mf / neg_mf.replace(0, np.nan)
    out["mfi_14"] = (100.0 - (100.0 / (1.0 + mfr))).fillna(50.0)

    out["volume_ma_20"] = _sma(volume, 20)
    out["volume_ma_ratio"] = volume / out["volume_ma_20"].replace(0, np.nan)
    out["volume_change_pct"] = volume.pct_change().clip(-5.0, 5.0)

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


def get_valid_model_dataframe(df_with_indicators: pd.DataFrame) -> pd.DataFrame:
    """Drop initial warmup NaN rows required by long-window indicators (e.g. EMA 200)."""
    required = [c for c in MODEL_FEATURE_COLUMNS if c in df_with_indicators.columns]
    return df_with_indicators.dropna(subset=required).reset_index(drop=True)
