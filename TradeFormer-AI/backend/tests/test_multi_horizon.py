"""Unit & integration tests for the 1-minute Multi-Horizon (5m / 15m / 30m) forecasting pipeline."""

from datetime import datetime, timedelta
import math

import numpy as np
import pandas as pd
import pytest
import torch

from app.data.binance_client import BinanceDataClient
from app.models.multi_horizon_transformer_lstm import (
    MultiHorizonTransformerLSTM,
    WeightedMultiHorizonHuberLoss,
)
from app.prediction.multi_horizon_predictor import (
    MultiHorizonModelNotTrainedError,
    predict_multi_horizon,
)
from app.preprocessing.multi_horizon import (
    MULTI_HORIZON_FEATURES,
    add_multi_horizon_targets,
    clean_and_engineer_1m_features,
    prepare_multi_horizon_splits,
)
from app.training.train_multi_horizon import (
    MultiHorizonTrainingConfig,
    train_multi_horizon_model,
)


def _make_1m_df(count: int = 450) -> pd.DataFrame:
    rows = BinanceDataClient._generate_labelled_sample_data("BTCUSDT", "1m", count=count)
    return pd.DataFrame(rows)


def test_1m_feature_engineering_and_target_alignment():
    df = _make_1m_df(300)
    val = BinanceDataClient.validate_market_data(df, timeframe="1m")
    assert val["valid"] is True
    assert val["missing_candles"] == 0

    feat_df, report = clean_and_engineer_1m_features(df)
    for col in MULTI_HORIZON_FEATURES:
        assert col in feat_df.columns
    assert report["duplicates_removed"] == 0

    tgt_df = add_multi_horizon_targets(feat_df)
    # Verify exact mathematical definition of r_5, r_15, r_30 aligned to row t
    c = feat_df["close"].values
    for idx in (0, 10, 50):
        assert np.isclose(tgt_df["target_r_5"].iloc[idx], math.log(c[idx + 5] / c[idx]))
        assert np.isclose(tgt_df["target_r_15"].iloc[idx], math.log(c[idx + 15] / c[idx]))
        assert np.isclose(tgt_df["target_r_30"].iloc[idx], math.log(c[idx + 30] / c[idx]))


def test_60_candle_sequences_and_train_only_scaler():
    df = _make_1m_df(500)
    splits = prepare_multi_horizon_splits(df, seq_len=60)
    assert splits["train_pack"].X.shape[1:] == (60, 16)
    assert splits["train_pack"].y_scaled.shape[1] == 3
    assert splits["val_pack"].X.shape[1:] == (60, 16)
    assert splits["test_pack"].X.shape[1:] == (60, 16)
    assert splits["scaler"].is_fitted is True


def test_multi_horizon_model_shapes_and_weighted_huber_loss():
    model = MultiHorizonTransformerLSTM(
        input_dim=16, d_model=32, num_heads=4, num_encoder_layers=2, lstm_hidden_size=16, dropout=0.2
    )
    x = torch.randn(8, 60, 16, requires_grad=True)
    y = torch.randn(8, 3)
    out = model(x)
    assert out.shape == (8, 3)

    loss_fn = WeightedMultiHorizonHuberLoss(w5=1 / 3, w15=1 / 3, w30=1 / 3, delta=1.0)
    loss = loss_fn(out, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None


def test_train_save_reload_and_verify_math_and_timestamps(monkeypatch, tmp_path):
    # Isolate artifact directory to tmp_path so production checkpoints stay untouched
    monkeypatch.setattr("app.training.train_multi_horizon.MULTI_HORIZON_MODELS_DIR", tmp_path)
    monkeypatch.setattr("app.prediction.multi_horizon_predictor.get_artifact_dir", lambda sym: tmp_path / sym.upper())

    df = _make_1m_df(520)

    # Untrained symbol raises explicit MODEL_NOT_TRAINED error (never fake predictions)
    with pytest.raises(MultiHorizonModelNotTrainedError):
        predict_multi_horizon(symbol="BTCUSDT", raw_1m_df=df)

    cfg = MultiHorizonTrainingConfig(
        symbol="BTCUSDT",
        seq_len=60,
        batch_size=32,
        epochs=4,
        early_stopping_patience=3,
        run_walk_forward=True,
        walk_forward_folds=2,
    )
    meta = train_multi_horizon_model(df, cfg)
    assert (tmp_path / "BTCUSDT" / "model_weights.pt").exists()
    assert (tmp_path / "BTCUSDT" / "feature_scaler.pkl").exists()
    assert (tmp_path / "BTCUSDT" / "config.json").exists()
    assert set(meta["metrics"]["test"].keys()) == {"5m", "15m", "30m"}

    pred = predict_multi_horizon(symbol="BTCUSDT", raw_1m_df=df, data_source_override="binance")
    assert pred["symbol"] == "BTCUSDT"
    assert pred["input_timeframe"] == "1m"
    assert pred["model_status"] == "READY"
    assert pred["data_status"] == "LIVE"

    ref_p = pred["reference_price"]
    ref_dt = datetime.fromisoformat(pred["reference_timestamp"])

    for key, minutes in (("5m", 5), ("15m", 15), ("30m", 30)):
        item = pred["forecasts"][key]
        expected_p = ref_p * math.exp(item["predicted_log_return"])
        expected_pct = ((expected_p / ref_p) - 1.0) * 100.0
        assert math.isclose(item["predicted_price"], expected_p, rel_tol=1e-4, abs_tol=0.05)
        assert math.isclose(item["expected_change_percent"], expected_pct, rel_tol=1e-3, abs_tol=0.01)
        target_dt = datetime.fromisoformat(item["target_timestamp"])
        assert target_dt - ref_dt == timedelta(minutes=minutes)
        assert item["direction"] in ("BULLISH", "BEARISH", "NEUTRAL")
