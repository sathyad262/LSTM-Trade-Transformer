"""Dedicated pytest suite for the Model Lab & Training Studio."""

from pathlib import Path
import pytest

from app.data.binance_client import BinanceDataClient
from app.database.model_lab_db import ModelLabDatabase
from app.database.sqlite_db import SQLiteDatabase
from app.services.model_lab_service import ModelLabService
from app.training.trainer import TrainingConfig


@pytest.fixture()
def lab_env(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "model_lab_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("app.services.model_lab_service.MODEL_LAB_CKPT_DIR", ckpt_dir)

    db_path = tmp_path / "lab_test.db"
    db = SQLiteDatabase(db_path=db_path)
    binance = BinanceDataClient(db=db, timeout=1.0)
    # Seed existing market candles to confirm migrations never touch existing data
    candles = binance._generate_labelled_sample_data("BTCUSDT", "1h", count=550)
    db.upsert_candles("BTCUSDT", "1h", candles, data_source="historical_sample_mode")

    service = ModelLabService(db=db, binance=binance)
    return {"db_path": db_path, "db": db, "binance": binance, "service": service}


def test_all_six_architectures_registered_and_existing_data_preserved(lab_env):
    service: ModelLabService = lab_env["service"]
    db: SQLiteDatabase = lab_env["db"]

    # Existing candles untouched
    assert db.count_candles("BTCUSDT", "1h") == 550

    models = service.lab_db.list_registered_models()
    keys = {m["model_key"] for m in models}
    assert keys == {"lstm", "gru", "transformer", "hybrid_lstm", "hybrid_gru", "hybrid_three_stream"}
    assert all(m["parameter_count"] > 1000 for m in models)


def test_training_persistence_checkpoint_reload_registry_and_explainability(lab_env):
    service: ModelLabService = lab_env["service"]
    db_path: Path = lab_env["db_path"]

    cfg = TrainingConfig(
        symbol="BTCUSDT",
        timeframe="1h",
        model_key="hybrid_lstm",
        epochs=3,
        patience=3,
        batch_size=32,
        lookback=20,
        use_pacf_lookback=False,
    )
    res = service.start_training(cfg, experiment_name="Unit Test Hybrid LSTM", blocking=True)
    exp_id = res["experiment_id"]
    ver_id = res["version"]["id"]

    assert res["epochs_trained"] == 3
    assert Path(res["checkpoint_path"]).exists()
    assert "mda" in res["metrics"]["test"]
    assert "r2" in res["metrics"]["test"]

    # Verify epoch logs persisted
    detail = service.lab_db.get_experiment_detail(exp_id)
    assert len(detail["logs"]) == 3
    assert set(detail["metrics"].keys()) == {"train", "val", "test"}

    # Simulate restart with brand-new DB connection -> experiment history persists!
    reloaded_lab_db = ModelLabDatabase(SQLiteDatabase(db_path=db_path))
    persisted_exps = reloaded_lab_db.list_experiments(symbol="BTCUSDT", timeframe="1h")
    assert any(e["id"] == exp_id for e in persisted_exps)

    # Checkpoint reload & forward pass verification
    verify = service.verify_checkpoint_reload(ver_id)
    assert verify["verified"] is True
    assert verify["scaler_fitted"] is True
    assert "price_return" in verify["output_keys"]

    # Registry stage lifecycle: Staging -> Production -> Archived
    prod = service.lab_db.update_version_stage(ver_id, "Production")
    assert prod["stage"] == "Production"
    arch = service.lab_db.update_version_stage(ver_id, "Archived")
    assert arch["stage"] == "Archived"

    # Real Explainable AI: SHAP + extracted PyTorch Self-Attention & Cross-Attention
    xai = service.get_explainability(symbol="BTCUSDT", timeframe="1h", model_key="hybrid_lstm")
    assert len(xai["shap"]["rankings"]) >= 10
    assert xai["attention"]["available"] is True
    assert len(xai["attention"]["self_attention_lags"]) == 20
    assert len(xai["attention"]["cross_t2r_lags"]) == 20
    assert len(xai["attention"]["cross_r2t_lags"]) == 20


def test_benchmark_ablation_and_walk_forward(lab_env):
    service: ModelLabService = lab_env["service"]

    # Sequential Benchmark across 2 distinct architectures
    bench = service.start_benchmark(
        symbol="BTCUSDT",
        timeframe="1h",
        model_keys=["lstm", "hybrid_gru"],
        epochs=3,
        batch_size=32,
        use_pacf_lookback=False,
        blocking=True,
    )
    assert bench["completed"] is True
    lb = service.get_benchmark_leaderboard("BTCUSDT", "1h")["leaderboard"]
    assert len(lb) == 2

    # Independent 4-variant Ablation Study
    abl = service.start_ablation(symbol="BTCUSDT", timeframe="1h", epochs=2, batch_size=32, blocking=True)
    assert abl["completed"] is True
    assert len(abl["results"]) == 4
    variant_keys = {r["variant_key"] for r in abl["results"]}
    assert variant_keys == {
        "full_hybrid_dva_pacf",
        "no_dva_directional_loss",
        "no_cross_attention",
        "fixed_lookback_60",
    }

    # Chronological Expanding-Window Walk-Forward
    wf = service.start_walk_forward(
        symbol="BTCUSDT", timeframe="1h", model_key="hybrid_lstm", n_folds=2, fold_epochs=2, blocking=True
    )
    assert wf["n_folds"] == 2
    assert len(service.lab_db.list_walk_forward_results("BTCUSDT", "1h")) == 1
