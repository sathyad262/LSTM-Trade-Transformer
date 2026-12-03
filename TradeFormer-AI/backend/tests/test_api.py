"""FastAPI endpoint integration tests using isolated temporary SQLite DB."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.training.trainer import TrainingConfig


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=tmp_path / "test_tradeformer.db", start_ws=False)
    app.state.binance.timeout = 2.0
    # Seed sample candles directly so tests run deterministically offline too
    sample = app.state.binance._generate_labelled_sample_data("BTCUSDT", "1h", count=950)
    app.state.db.upsert_candles("BTCUSDT", "1h", sample, data_source="historical_sample_mode")
    # Train one lightweight hybrid model synchronously for prediction & backtest endpoints
    cfg = TrainingConfig(
        symbol="BTCUSDT",
        timeframe="1h",
        model_key="hybrid_lstm",
        epochs=3,
        patience=2,
        lookback=20,
        use_pacf_lookback=False,
    )
    app.state.service.start_training(cfg, blocking=True)
    with TestClient(app) as c:
        yield c


def test_core_rest_endpoints(client: TestClient):
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["platform"] == "LSTM Trade Transformer"

    r_klines = client.get("/api/market/klines", params={"symbol": "BTCUSDT", "timeframe": "1h", "limit": 100})
    assert r_klines.status_code == 200
    assert r_klines.json()["count"] == 100

    r_ind = client.get("/api/market/indicators", params={"symbol": "BTCUSDT", "timeframe": "1h", "limit": 80})
    assert r_ind.status_code == 200
    assert "rsi_14" in r_ind.json()["latest"]

    r_models = client.get("/api/models", params={"symbol": "BTCUSDT", "timeframe": "1h"})
    assert r_models.status_code == 200
    assert len(r_models.json()["models"]) == 6

    r_pred = client.post(
        "/api/predictions/run",
        json={"symbol": "BTCUSDT", "timeframe": "1h", "model_key": "hybrid_lstm"},
    )
    assert r_pred.status_code == 200
    pred_json = r_pred.json()
    assert pred_json["signal"] in ("BUY", "SELL", "HOLD")
    assert pred_json["predicted_price"] > 0

    r_hist = client.get("/api/predictions/history")
    assert r_hist.status_code == 200
    assert len(r_hist.json()["history"]) >= 1

    r_reg = client.get("/api/regime/current", params={"symbol": "BTCUSDT", "timeframe": "1h", "model_key": "hybrid_lstm"})
    assert r_reg.status_code == 200
    assert r_reg.json()["model_trained"] is True

    r_risk = client.get("/api/risk/analysis", params={"symbol": "BTCUSDT", "timeframe": "1h", "model_key": "hybrid_lstm"})
    assert r_risk.status_code == 200
    assert 0.0 <= r_risk.json()["risk_score"] <= 100.0

    r_bt = client.post(
        "/api/backtest/run",
        json={"symbol": "BTCUSDT", "timeframe": "1h", "model_key": "hybrid_lstm", "initial_capital": 10000},
    )
    assert r_bt.status_code == 200
    assert len(r_bt.json()["equity_curve"]) > 10

    r_fi = client.get("/api/features/importance", params={"symbol": "BTCUSDT", "timeframe": "1h"})
    assert r_fi.status_code == 200
    assert len(r_fi.json()["shap"]["rankings"]) > 5

    r_set = client.put("/api/settings", json={"max_risk_score": 70.0})
    assert r_set.status_code == 200
    assert r_set.json()["max_risk_score"] == 70.0
