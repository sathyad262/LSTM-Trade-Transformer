"""
Data preprocessing, leak-free train-only scaling, chronological splitting,
sliding window sequence generation, and PACF-based adaptive lookback selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from statsmodels.tsa.stattools import pacf


def clean_ohlcv_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean raw OHLCV data without look-ahead leakage:
      - Chronological sorting by open_time
      - Duplicate removal on open_time
      - Invalid price/volume filtering (<= 0 prices, high < low, negative volume)
      - Missing-value detection & removal
    """
    report = {
        "initial_rows": int(len(df)),
        "duplicates_removed": 0,
        "invalid_rows_removed": 0,
        "missing_rows_removed": 0,
        "final_rows": 0,
    }
    if df.empty:
        return df.copy(), report

    cleaned = df.copy()
    cleaned = cleaned.sort_values("open_time", ascending=True)

    before_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["open_time"], keep="last")
    report["duplicates_removed"] = int(before_dup - len(cleaned))

    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    before_na = len(cleaned)
    cleaned = cleaned.dropna(subset=numeric_cols)
    report["missing_rows_removed"] = int(before_na - len(cleaned))

    valid_mask = (
        (cleaned["open"] > 0)
        & (cleaned["high"] > 0)
        & (cleaned["low"] > 0)
        & (cleaned["close"] > 0)
        & (cleaned["high"] >= cleaned["low"])
        & (cleaned["volume"] >= 0)
    )
    before_valid = len(cleaned)
    cleaned = cleaned.loc[valid_mask].reset_index(drop=True)
    report["invalid_rows_removed"] = int(before_valid - len(cleaned))

    cleaned["log_return"] = compute_log_returns(cleaned["close"])
    report["final_rows"] = int(len(cleaned))
    return cleaned, report


def compute_log_returns(close: pd.Series) -> pd.Series:
    """r(t) = ln(P(t) / P(t-1))."""
    return np.log(close / close.shift(1))


def compute_pacf_lookback(
    log_returns: pd.Series | np.ndarray,
    min_lookback: int = 16,
    max_lookback: int = 90,
    default_lookback: int = 60,
    alpha_z: float = 1.96,
) -> Dict[str, object]:
    """
    Compute PACF-based adaptive lookback window on squared log returns (volatility clustering).
    Uses ONLY the provided training series to prevent look-ahead leakage.
    """
    arr = np.asarray(log_returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)

    if n < max(min_lookback * 3, 60):
        return {
            "lookback": default_lookback,
            "method": "fallback_insufficient_data",
            "confidence_bound": 0.0,
            "significant_lags": [],
            "pacf_values": [],
        }

    sq_returns = arr ** 2
    max_allowed_lag = min(max_lookback, (n // 2) - 2)
    if max_allowed_lag < min_lookback:
        return {
            "lookback": min(default_lookback, max_allowed_lag),
            "method": "fallback_short_series",
            "confidence_bound": 0.0,
            "significant_lags": [],
            "pacf_values": [],
        }

    try:
        pacf_vals = pacf(sq_returns, nlags=max_allowed_lag, method="ywm")
    except Exception:
        pacf_vals = pacf(sq_returns, nlags=max_allowed_lag)

    conf_bound = float(alpha_z / np.sqrt(n))
    sig_lags = [int(lag) for lag in range(1, len(pacf_vals)) if abs(pacf_vals[lag]) > conf_bound]
    if sig_lags:
        chosen = int(np.clip(sig_lags[-1], min_lookback, max_lookback))
        method = "pacf_adaptive"
    else:
        chosen = default_lookback
        method = "pacf_no_sig_lag_default"

    return {
        "lookback": chosen,
        "method": method,
        "confidence_bound": round(conf_bound, 5),
        "significant_lags": sig_lags[:25],
        "pacf_values": [round(float(v), 5) for v in pacf_vals[1 : min(41, len(pacf_vals))]],
    }


def chronological_split_indices(
    n_samples: int, train_ratio: float = 0.70, val_ratio: float = 0.15
) -> Tuple[int, int]:
    """Return strict chronological split boundaries (train_end, val_end)."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Invalid split ratios: require train_ratio + val_ratio < 1.0")
    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))
    return train_end, val_end


class FeatureScalerSuite:
    """
    Column-grouped scaler supporting StandardScaler, RobustScaler, and MinMaxScaler.
    ALWAYS fitted strictly on training data to eliminate look-ahead leakage.
    """

    ROBUST_KEYWORDS = ("volume", "obv", "atr", "macd", "bb_width", "rolling_std", "vol_change", "vol_ma")
    MINMAX_KEYWORDS = ("rsi", "stoch", "mfi")

    def __init__(self, mode: str = "hybrid"):
        """
        mode:
          - 'hybrid': StandardScaler for price/trend, RobustScaler for vol/volume/MACD, MinMax[-1,1] for oscillators
          - 'standard': StandardScaler for all features
          - 'robust': RobustScaler for all features
          - 'minmax': MinMaxScaler(-1, 1) for all features
        """
        self.mode = mode
        self.feature_names: List[str] = []
        self.std_idx: List[int] = []
        self.rob_idx: List[int] = []
        self.mm_idx: List[int] = []
        self.sc_std = StandardScaler()
        self.sc_rob = RobustScaler()
        self.sc_mm = MinMaxScaler(feature_range=(-1.0, 1.0))
        self.target_scaler = StandardScaler()
        self.is_fitted = False

    def _assign_indices(self, feature_names: List[str]) -> None:
        self.feature_names = list(feature_names)
        if self.mode == "standard":
            self.std_idx = list(range(len(feature_names)))
            self.rob_idx, self.mm_idx = [], []
        elif self.mode == "robust":
            self.rob_idx = list(range(len(feature_names)))
            self.std_idx, self.mm_idx = [], []
        elif self.mode == "minmax":
            self.mm_idx = list(range(len(feature_names)))
            self.std_idx, self.rob_idx = [], []
        else:
            self.std_idx, self.rob_idx, self.mm_idx = [], [], []
            for idx, name in enumerate(feature_names):
                low = name.lower()
                if any(k in low for k in self.MINMAX_KEYWORDS):
                    self.mm_idx.append(idx)
                elif any(k in low for k in self.ROBUST_KEYWORDS):
                    self.rob_idx.append(idx)
                else:
                    self.std_idx.append(idx)

    def fit(self, X_train: np.ndarray, y_return_train: np.ndarray, feature_names: List[str]) -> "FeatureScalerSuite":
        self._assign_indices(feature_names)
        X_train = np.asarray(X_train, dtype=np.float64)
        y_return_train = np.asarray(y_return_train, dtype=np.float64).reshape(-1, 1)

        if self.std_idx:
            self.sc_std.fit(X_train[:, self.std_idx])
        if self.rob_idx:
            self.sc_rob.fit(X_train[:, self.rob_idx])
        if self.mm_idx:
            self.sc_mm.fit(X_train[:, self.mm_idx])
        self.target_scaler.fit(y_return_train)
        self.is_fitted = True
        return self

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("FeatureScalerSuite must be fitted on training data before transform.")
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros_like(X, dtype=np.float32)
        if self.std_idx:
            out[:, self.std_idx] = self.sc_std.transform(X[:, self.std_idx])
        if self.rob_idx:
            out[:, self.rob_idx] = self.sc_rob.transform(X[:, self.rob_idx])
        if self.mm_idx:
            out[:, self.mm_idx] = self.sc_mm.transform(X[:, self.mm_idx])
        return np.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0)

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("FeatureScalerSuite must be fitted before transform_target.")
        return self.target_scaler.transform(np.asarray(y, dtype=np.float64).reshape(-1, 1)).flatten().astype(np.float32)

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        arr = np.asarray(y_scaled, dtype=np.float64).reshape(-1, 1)
        return self.target_scaler.inverse_transform(arr).flatten()


@dataclass
class SequenceDatasetPack:
    X: np.ndarray              # (N, seq_len, F)
    y_return: np.ndarray       # (N,) scaled next-candle log return
    y_regime: np.ndarray       # (N,) int class: 0=Bearish, 1=Sideways, 2=Bullish
    y_vol_class: np.ndarray    # (N,) int class: 0=Low, 1=Medium, 2=High
    y_vol_cont: np.ndarray     # (N,) float realized volatility
    y_risk: np.ndarray         # (N,) float risk score in [0, 1] (scaled from 0-100)
    vol_proxy: np.ndarray      # (N,) float normalized volatility proxy in [0, 1] at candle t
    end_indices: np.ndarray    # (N,) row index of the decision candle t in parent df


def build_sliding_windows(
    X_scaled: np.ndarray,
    y_return_scaled: np.ndarray,
    y_regime: np.ndarray,
    y_vol_class: np.ndarray,
    y_vol_cont: np.ndarray,
    y_risk: np.ndarray,
    vol_proxy: np.ndarray,
    lookback: int,
    start_idx: int,
    end_idx: int,
) -> SequenceDatasetPack:
    """
    Construct sliding windows [i - lookback + 1 .. i] predicting targets at i (which correspond to t+1).
    Only uses indices within [start_idx, end_idx) so splits remain strictly chronological.
    """
    X_list, yr_list, yreg_list, yvc_list, yvcont_list, yrisk_list, vp_list, idx_list = (
        [], [], [], [], [], [], [], []
    )
    first_i = max(start_idx, lookback - 1)
    for i in range(first_i, end_idx):
        X_list.append(X_scaled[i - lookback + 1 : i + 1])
        yr_list.append(y_return_scaled[i])
        yreg_list.append(y_regime[i])
        yvc_list.append(y_vol_class[i])
        yvcont_list.append(y_vol_cont[i])
        yrisk_list.append(y_risk[i])
        vp_list.append(vol_proxy[i])
        idx_list.append(i)

    if not X_list:
        F = X_scaled.shape[1]
        return SequenceDatasetPack(
            X=np.empty((0, lookback, F), dtype=np.float32),
            y_return=np.empty((0,), dtype=np.float32),
            y_regime=np.empty((0,), dtype=np.int64),
            y_vol_class=np.empty((0,), dtype=np.int64),
            y_vol_cont=np.empty((0,), dtype=np.float32),
            y_risk=np.empty((0,), dtype=np.float32),
            vol_proxy=np.empty((0,), dtype=np.float32),
            end_indices=np.empty((0,), dtype=np.int64),
        )

    return SequenceDatasetPack(
        X=np.asarray(X_list, dtype=np.float32),
        y_return=np.asarray(yr_list, dtype=np.float32),
        y_regime=np.asarray(yreg_list, dtype=np.int64),
        y_vol_class=np.asarray(yvc_list, dtype=np.int64),
        y_vol_cont=np.asarray(yvcont_list, dtype=np.float32),
        y_risk=np.asarray(yrisk_list, dtype=np.float32),
        vol_proxy=np.asarray(vp_list, dtype=np.float32),
        end_indices=np.asarray(idx_list, dtype=np.int64),
    )
