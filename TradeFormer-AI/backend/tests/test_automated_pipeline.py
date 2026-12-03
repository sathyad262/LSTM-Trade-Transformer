"""Comprehensive tests for Binance Vision resampling, 35-feature pipeline, 6 architectures,
atomic checkpoint verification, strict AI Prediction resolution, and 72-config queue."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from app.data.binance_client import BinanceDataClient
from app.data.binance_vision_downloader import BinanceVisionDownloader
from app.database.model_lab_db import ModelLabDatabase
from app.database.sqlite_db import SQLiteDatabase
from app.features.automated_features import (
    AUTOMATED_FEATURE_COLUMNS,
    AutomatedScalerBundle,
    attach_multi_horizon_and_task_targets,
    compute_automated_features,
)
from app.models.checkpoint_registry import (
    AutomatedMultiHorizonModel,
    CheckpointRegistry,
)
from app.prediction.verified_predictor import run_inference_on_verified_checkpoint
from app.services.platform_service import PlatformService
from app.training.automated_orchestrator import ALL_MODEL_KEYS, AutomatedTrainingOrchestrator


def _make_1m_df(symbol: str = "BTCUSDT", count: int = 12000) -> pd.DataFrame:
    rows = BinanceDataClient._generate_labelled_sample_data(symbol, "1m", count=count)
    df = pd.DataFrame(rows)
    df["taker_buy_base_vol"] = df["volume"] * 0.52
    return df


def test_chunked_1m_resampling_into_all_four_timeframes(tmp_path):
    dl = BinanceVisionDownloader(base_dir=tmp_path / "vision")
    df_1m = _make_1m_df("BTCUSDT", count=5000)  # ~3.4 days of 1m candles
    pq_path = dl._raw_1m_dir("BTCUSDT") / "BTCUSDT-1m-2025-01.parquet"
    df_1m.to_parquet(pq_path, index=False)

    summary = dl.resample_all_timeframes("BTCUSDT")
    assert set(summary.keys()) == {"15m", "1h", "4h", "1d"}
    for tf in ("15m", "1h", "4h", "1d"):
        assert summary[tf]["validation_status"] == "VALID"
        assert summary[tf]["total_candles"] > 0

    df_15m = dl.load_timeframe_df("BTCUSDT", "15m")
    assert len(df_15m) >= 300
    assert df_15m["open_time"].is_monotonic_increasing


def test_35_features_and_train_only_scaling_no_leakage():
    df_15m = pd.DataFrame(BinanceDataClient._generate_labelled_sample_data("ETHUSDT", "15m", count=600))
    df_15m["taker_buy_base_vol"] = df_15m["volume"] * 0.51
    feat_df = compute_automated_features(df_15m)
    for col in AUTOMATED_FEATURE_COLUMNS:
        assert col in feat_df.columns, f"Missing feature {col}"

    target_df, _ = attach_multi_horizon_and_task_targets(feat_df, None, train_end_idx=250)
    X = target_df[AUTOMATED_FEATURE_COLUMNS].values
    y_next = target_df["target_next_log_return"].values
    y_hor = target_df[["target_r_5", "target_r_15", "target_r_30"]].values

    scaler = AutomatedScalerBundle(AUTOMATED_FEATURE_COLUMNS).fit(X[:200], y_next[:200], y_hor[:200])
    center_before = scaler.feature_scaler.center_.copy()
    # Extreme future values must not alter fitted training scaler
    _ = scaler.transform_X(X[200:] * 1000.0 + 50000.0)
    assert np.allclose(scaler.feature_scaler.center_, center_before)


@pytest.mark.parametrize("model_key", ALL_MODEL_KEYS)
def test_all_six_architectures_multi_horizon_forward_pass(model_key):
    model = AutomatedMultiHorizonModel(model_key=model_key, input_dim=len(AUTOMATED_FEATURE_COLUMNS))
    x = torch.randn(4, 30, len(AUTOMATED_FEATURE_COLUMNS))
    out = model(x)
    assert out["price_return"].shape == (4,)
    assert out["regime_logits"].shape == (4, 3)
    assert out["horizon_returns"].shape == (4, 3)
    assert torch.isfinite(out["horizon_returns"]).all()


def test_btcusdt_lstm_15m_train_atomic_checkpoint_strict_lookup_and_inference(tmp_path):
    db = SQLiteDatabase(db_path=tmp_path / "auto_test.db")
    binance = BinanceDataClient(db=db, timeout=1.0)
    lab_db = ModelLabDatabase(db)
    dl = BinanceVisionDownloader(base_dir=tmp_path / "vision")
    registry = CheckpointRegistry(base_dir=tmp_path / "registry")
    orch = AutomatedTrainingOrchestrator(lab_db=lab_db, binance=binance, downloader=dl, registry=registry)

    # Seed realistic 15m candles in SQLite & pass directly to train_single_configuration
    df_15m = pd.DataFrame(BinanceDataClient._generate_labelled_sample_data("BTCUSDT", "15m", count=700))
    df_15m["taker_buy_base_vol"] = df_15m["volume"] * 0.5
    db.upsert_candles("BTCUSDT", "15m", df_15m.to_dict(orient="records"), data_source="historical_sample_mode")

    ckpt = orch.train_single_configuration(
        symbol="BTCUSDT",
        model_key="lstm",
        timeframe="15m",
        epochs=3,
        batch_size=32,
        seq_len=30,
        raw_df_override=df_15m,
    )
    assert ckpt["checkpoint_id"] == "BTCUSDT_LSTM_15M_v1"
    assert ckpt["status"] == "READY FOR PREDICTION"
    assert Path(ckpt["weights_path"]).exists()
    assert Path(ckpt["scaler_path"]).exists()

    # Integrity verification passes on valid checkpoint
    ver = registry.verify_checkpoint_dir(ckpt["checkpoint_dir"])
    assert ver["verified"] is True
    assert ver["inference_latency_ms"] >= 0.0

    # Strict exact-match lookup: BTCUSDT + lstm + 15m resolves; ETHUSDT / 1h / gru MUST NOT fallback!
    assert lab_db.get_active_checkpoint("BTCUSDT", "lstm", "15m") is not None
    assert lab_db.get_active_checkpoint("ETHUSDT", "lstm", "15m") is None
    assert lab_db.get_active_checkpoint("BTCUSDT", "lstm", "1h") is None
    assert lab_db.get_active_checkpoint("BTCUSDT", "gru", "15m") is None

    # PlatformService AI Prediction resolves BTCUSDT LSTM 15m cleanly & rejects untrained ETHUSDT
    platform = PlatformService(db=db, binance=binance)
    pred = platform.run_prediction("BTCUSDT", "15m", "lstm")
    assert pred["checkpoint_id"] == "BTCUSDT_LSTM_15M_v1"
    assert pred["predicted_price"] > 0
    assert set(pred["multi_horizon"]["forecasts"].keys()) == {"5m", "15m", "30m"}

    with pytest.raises(FileNotFoundError, match="No verified trained checkpoint available"):
        platform.run_prediction("ETHUSDT", "15m", "lstm")

    # 72-config matrix tracks exactly 72 combinations with 1 READY
    matrix = orch.get_72_config_matrix()
    assert matrix["total_configurations"] == 72
    assert matrix["counts"]["ready"] == 1
