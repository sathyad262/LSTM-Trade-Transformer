"""Unit tests for preprocessing, leak-free train-only scaling, chronological splitting, and PACF."""

import numpy as np
import pandas as pd
import pytest

from app.data.binance_client import BinanceDataClient
from app.preprocessing.pipeline import (
    FeatureScalerSuite,
    chronological_split_indices,
    clean_ohlcv_dataframe,
    compute_log_returns,
    compute_pacf_lookback,
)


def _sample_df(n=400):
    rows = BinanceDataClient._generate_labelled_sample_data("BTCUSDT", "1h", count=n)
    return pd.DataFrame(rows)


def test_clean_ohlcv_deduplicates_sorts_and_filters_invalid():
    df = _sample_df(100)
    # Shuffle, inject duplicate, inject invalid negative price & high < low
    dup = df.iloc[[5]].copy()
    bad = df.iloc[[10]].copy()
    bad["close"] = -5.0
    bad["open_time"] = bad["open_time"] + 1
    mixed = pd.concat([df.iloc[::-1], dup, bad], ignore_index=True)

    cleaned, report = clean_ohlcv_dataframe(mixed)
    assert report["duplicates_removed"] == 1
    assert report["invalid_rows_removed"] == 1
    assert cleaned["open_time"].is_monotonic_increasing
    assert (cleaned["close"] > 0).all()


def test_log_return_equation():
    s = pd.Series([100.0, 110.0, 99.0])
    r = compute_log_returns(s)
    assert np.isnan(r.iloc[0])
    assert np.isclose(r.iloc[1], np.log(110.0 / 100.0))
    assert np.isclose(r.iloc[2], np.log(99.0 / 110.0))


def test_scalers_fit_strictly_on_train_without_leakage():
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(100, 4))
    y_train = rng.normal(0.0, 0.01, size=(100,))
    # Extreme future regime shift in test data should NOT alter fitted scaler stats
    X_test_extreme = rng.normal(500.0, 100.0, size=(30, 4))

    names = ["log_return", "atr_pct", "rsi_14", "ema_9_dist"]
    suite = FeatureScalerSuite(mode="hybrid").fit(X_train, y_train, names)
    mean_before = suite.sc_std.mean_.copy()
    _ = suite.transform_X(X_test_extreme)
    assert np.allclose(suite.sc_std.mean_, mean_before)


def test_chronological_split_and_pacf_bounds():
    tr, va = chronological_split_indices(1000, 0.70, 0.15)
    assert tr == 700 and va == 850

    df = _sample_df(400)
    rets = compute_log_returns(df["close"]).dropna().values
    pacf_res = compute_pacf_lookback(rets, min_lookback=16, max_lookback=70)
    assert 16 <= pacf_res["lookback"] <= 70
