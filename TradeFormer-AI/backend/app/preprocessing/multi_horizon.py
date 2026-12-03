"""
Dedicated Multi-Horizon (5m / 15m / 30m) Data Preprocessing Pipeline on 1-minute OHLCV candles.

Features (16 total):
  open, high, low, close, volume, log_return, rsi_14, macd,
  ema_9, ema_21, sma_20, atr_14, bb_width, obv, volume_change_pct, rolling_volatility

Targets (aligned strictly to the final input candle t):
  r_5  = ln(C[t+5]  / C[t])
  r_15 = ln(C[t+15] / C[t])
  r_30 = ln(C[t+30] / C[t])

Guarantees:
  - Missing candle detection, duplicate removal, chronological sorting
  - Zero future leakage into input features
  - Chronological train / validation / test splits (70% / 15% / 15%)
  - Feature scalers fitted exclusively on training data
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from app.config import TIMEFRAME_MS


HORIZONS: Tuple[int, int, int] = (5, 15, 30)
HORIZON_KEYS: Tuple[str, str, str] = ("5m", "15m", "30m")

MULTI_HORIZON_FEATURES: List[str] = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "log_return",
    "rsi_14",
    "macd",
    "ema_9",
    "ema_21",
    "sma_20",
    "atr_14",
    "bb_width",
    "obv",
    "volume_change_pct",
    "rolling_volatility",
]


def detect_missing_candles(df: pd.DataFrame, timeframe: str = "1m") -> Dict[str, Any]:
    """Detect timestamp gaps in chronological 1-minute candle records."""
    step_ms = TIMEFRAME_MS.get(timeframe, 60_000)
    if df.empty or len(df) < 2:
        return {"missing_candles": 0, "gap_events": 0, "max_gap_candles": 0}
    times = np.sort(df["open_time"].astype(np.int64).unique())
    diffs = np.diff(times)
    gap_mask = diffs > step_ms
    if not np.any(gap_mask):
        return {"missing_candles": 0, "gap_events": 0, "max_gap_candles": 0}
    missed = (diffs[gap_mask] // step_ms) - 1
    return {
        "missing_candles": int(np.sum(missed)),
        "gap_events": int(len(missed)),
        "max_gap_candles": int(np.max(missed)),
    }


def clean_and_engineer_1m_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean raw 1-minute OHLCV candles and compute all 16 required features strictly causally.
    Never uses future candles.
    """
    if df.empty:
        raise ValueError("Input 1-minute OHLCV DataFrame is empty.")

    initial_rows = int(len(df))
    out = df.copy()
    out = out.sort_values("open_time", ascending=True)
    before_dup = len(out)
    out = out.drop_duplicates(subset=["open_time"], keep="last")
    duplicates_removed = int(before_dup - len(out))

    # Filter only closed candles if column is present
    if "is_closed" in out.columns:
        out = out[out["is_closed"] == 1].copy()

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    valid_mask = (
        (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
        & (out["high"] >= out["low"])
        & (out["volume"] >= 0)
    )
    out = out.loc[valid_mask].dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)

    gap_info = detect_missing_candles(out, timeframe="1m")

    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)

    # Log Returns
    out["log_return"] = np.log(close / close.shift(1))

    # Moving Averages: EMA 9, EMA 21, SMA 20
    out["ema_9"] = close.ewm(span=9, adjust=False, min_periods=9).mean()
    out["ema_21"] = close.ewm(span=21, adjust=False, min_periods=21).mean()
    out["sma_20"] = close.rolling(window=20, min_periods=20).mean()

    # RSI 14 (Wilder smoothing)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["macd"] = ema12 - ema26

    # ATR 14
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # Bollinger Band Width (20, 2)
    bb_std = close.rolling(window=20, min_periods=20).std()
    bb_upper = out["sma_20"] + 2.0 * bb_std
    bb_lower = out["sma_20"] - 2.0 * bb_std
    out["bb_width"] = (bb_upper - bb_lower) / out["sma_20"].replace(0, np.nan)

    # OBV & Volume Change
    direction = np.sign(close.diff()).fillna(0.0)
    out["obv"] = (direction * volume).cumsum()
    out["volume_change_pct"] = volume.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5.0, 5.0)

    # Rolling Volatility (20-minute rolling std of 1-minute log returns)
    out["rolling_volatility"] = out["log_return"].rolling(window=20, min_periods=20).std()

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out = out.dropna(subset=MULTI_HORIZON_FEATURES).reset_index(drop=True)

    report = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "final_feature_rows": int(len(out)),
        **gap_info,
    }
    return out, report


def add_multi_horizon_targets(feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct cumulative log-return targets aligned to the final input candle index t:
      r_5  = ln(C[t+5]  / C[t])
      r_15 = ln(C[t+15] / C[t])
      r_30 = ln(C[t+30] / C[t])
    Drops the last 30 rows where future targets do not yet exist.
    """
    out = feature_df.copy().reset_index(drop=True)
    close = out["close"].astype(float)
    out["target_r_5"] = np.log(close.shift(-5) / close)
    out["target_r_15"] = np.log(close.shift(-15) / close)
    out["target_r_30"] = np.log(close.shift(-30) / close)
    out = out.dropna(subset=["target_r_5", "target_r_15", "target_r_30"]).reset_index(drop=True)
    return out


class MultiHorizonFeatureScaler:
    """
    Train-only feature normalizer for 1-minute multi-horizon sequences.
    Uses RobustScaler so heavy-tailed crypto volume/OBV spikes never distort gradients.
    """

    def __init__(self, feature_names: List[str] = None):
        self.feature_names = list(feature_names or MULTI_HORIZON_FEATURES)
        self.x_scaler = RobustScaler()
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None
        self.is_fitted = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "MultiHorizonFeatureScaler":
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.float64)
        if X_arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Feature dimension mismatch: expected {len(self.feature_names)}, got {X_arr.shape[1]}"
            )
        self.x_scaler.fit(X_arr)
        self.y_mean = np.mean(y_arr, axis=0)
        self.y_std = np.maximum(np.std(y_arr, axis=0), 1e-6)
        self.is_fitted = True
        return self

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("MultiHorizonFeatureScaler must be fitted on training data before transform.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Incorrect feature dimensions: expected {len(self.feature_names)}, got {X_arr.shape[1]}"
            )
        scaled = self.x_scaler.transform(X_arr)
        return np.clip(np.nan_to_num(scaled, nan=0.0, posinf=8.0, neginf=-8.0), -10.0, 10.0).astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.y_mean is None or self.y_std is None:
            raise RuntimeError("MultiHorizonFeatureScaler must be fitted before transform_y.")
        y_arr = np.asarray(y, dtype=np.float64)
        return ((y_arr - self.y_mean) / self.y_std).astype(np.float32)

    def inverse_transform_y(self, y_scaled: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.y_mean is None or self.y_std is None:
            raise RuntimeError("MultiHorizonFeatureScaler must be fitted before inverse_transform_y.")
        y_arr = np.asarray(y_scaled, dtype=np.float64)
        return y_arr * self.y_std + self.y_mean


@dataclass
class MultiHorizonSplitPack:
    X: np.ndarray            # (N, seq_len, F)
    y_scaled: np.ndarray     # (N, 3) standardized targets for training stability
    y_raw: np.ndarray        # (N, 3) raw cumulative log returns [r_5, r_15, r_30]
    ref_prices: np.ndarray   # (N,) reference close price C[t]
    ref_times: np.ndarray    # (N,) open_time of candle t (ms)
    close_times: np.ndarray  # (N,) close_time of candle t (ms)


def build_multi_horizon_sequences(
    X_scaled: np.ndarray,
    y_scaled: np.ndarray,
    y_raw: np.ndarray,
    ref_prices: np.ndarray,
    ref_times: np.ndarray,
    close_times: np.ndarray,
    seq_len: int,
    start_idx: int,
    end_idx: int,
) -> MultiHorizonSplitPack:
    """
    Build sliding windows [t - seq_len + 1 .. t] aligned to targets at t (r_5, r_15, r_30).
    """
    first_t = max(start_idx, seq_len - 1)
    X_list, ys_list, yr_list, p_list, rt_list, ct_list = [], [], [], [], [], []
    for t in range(first_t, end_idx):
        X_list.append(X_scaled[t - seq_len + 1 : t + 1])
        ys_list.append(y_scaled[t])
        yr_list.append(y_raw[t])
        p_list.append(ref_prices[t])
        rt_list.append(ref_times[t])
        ct_list.append(close_times[t])

    if not X_list:
        F = X_scaled.shape[1]
        return MultiHorizonSplitPack(
            X=np.empty((0, seq_len, F), dtype=np.float32),
            y_scaled=np.empty((0, 3), dtype=np.float32),
            y_raw=np.empty((0, 3), dtype=np.float64),
            ref_prices=np.empty((0,), dtype=np.float64),
            ref_times=np.empty((0,), dtype=np.int64),
            close_times=np.empty((0,), dtype=np.int64),
        )

    return MultiHorizonSplitPack(
        X=np.asarray(X_list, dtype=np.float32),
        y_scaled=np.asarray(ys_list, dtype=np.float32),
        y_raw=np.asarray(yr_list, dtype=np.float64),
        ref_prices=np.asarray(p_list, dtype=np.float64),
        ref_times=np.asarray(rt_list, dtype=np.int64),
        close_times=np.asarray(ct_list, dtype=np.int64),
    )


def prepare_multi_horizon_splits(
    raw_1m_df: pd.DataFrame,
    seq_len: int = 60,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, Any]:
    """
    Full leak-free chronological split pipeline for 1-minute multi-horizon forecasting.
    Fits MultiHorizonFeatureScaler exclusively on the training partition.
    """
    feat_df, clean_report = clean_and_engineer_1m_features(raw_1m_df)
    target_df = add_multi_horizon_targets(feat_df)

    n = len(target_df)
    min_needed = seq_len + 120
    if n < min_needed:
        raise ValueError(
            f"Insufficient 1-minute historical data ({n} usable rows after indicators & 30m target alignment). "
            f"Need at least {min_needed} rows."
        )

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_all = target_df[MULTI_HORIZON_FEATURES].values.astype(np.float64)
    y_all = target_df[["target_r_5", "target_r_15", "target_r_30"]].values.astype(np.float64)
    ref_prices = target_df["close"].values.astype(np.float64)
    ref_times = target_df["open_time"].values.astype(np.int64)
    close_times = (
        target_df["close_time"].values.astype(np.int64)
        if "close_time" in target_df.columns
        else ref_times + 59_999
    )

    # Fit scaler STRICTLY on training observations [0 : train_end]
    scaler = MultiHorizonFeatureScaler(MULTI_HORIZON_FEATURES)
    scaler.fit(X_all[:train_end], y_all[:train_end])

    X_scaled = scaler.transform_X(X_all)
    y_scaled = scaler.transform_y(y_all)

    # Keep a 30-candle embargo gap between splits so 30m targets in train do not overlap val/test labels
    train_pack = build_multi_horizon_sequences(
        X_scaled, y_scaled, y_all, ref_prices, ref_times, close_times, seq_len, 0, max(seq_len, train_end - 30)
    )
    val_pack = build_multi_horizon_sequences(
        X_scaled, y_scaled, y_all, ref_prices, ref_times, close_times, seq_len, train_end, max(train_end + 1, val_end - 30)
    )
    test_pack = build_multi_horizon_sequences(
        X_scaled, y_scaled, y_all, ref_prices, ref_times, close_times, seq_len, val_end, n
    )

    return {
        "clean_report": clean_report,
        "feature_names": list(MULTI_HORIZON_FEATURES),
        "scaler": scaler,
        "train_pack": train_pack,
        "val_pack": val_pack,
        "test_pack": test_pack,
        "total_rows": n,
        "seq_len": seq_len,
    }
