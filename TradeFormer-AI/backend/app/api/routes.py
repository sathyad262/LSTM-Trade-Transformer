"""All REST API routes and WebSocket endpoint for TradeFormer AI."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

from app.api.schemas import (
    AllTimeframeLiteral,
    BacktestRequest,
    ModelKeyLiteral,
    MultiHorizonForecastResponse,
    MultiHorizonMetricsResponse,
    MultiHorizonPredictRequest,
    MultiHorizonStatusResponse,
    MultiHorizonTrainRequest,
    PredictionRequest,
    SettingsUpdateRequest,
    SymbolLiteral,
    TimeframeLiteral,
    TrainModelRequest,
)
from app.backtesting.engine import BacktestConfig
from app.data.ws_manager import MarketWebSocketManager
from app.prediction.multi_horizon_predictor import MultiHorizonModelNotTrainedError
from app.services.platform_service import PlatformService
from app.training.train_multi_horizon import MultiHorizonTrainingConfig
from app.training.trainer import TrainingConfig


def create_api_router(service: PlatformService, ws_manager: MarketWebSocketManager) -> APIRouter:
    router = APIRouter()

    # ---- Market Data ----
    @router.get("/api/market/overview")
    def market_overview():
        return service.get_market_overview(ws_prices=ws_manager.latest_prices)

    @router.get("/api/market/klines")
    def market_klines(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: Optional[AllTimeframeLiteral] = Query(default=None),
        interval: Optional[AllTimeframeLiteral] = Query(default=None),
        limit: int = Query(default=300, ge=10, le=2000),
        refresh: bool = Query(default=False),
    ):
        tf = interval or timeframe or "1h"
        try:
            return service.get_klines(symbol, tf, limit=limit, refresh=refresh)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/api/market/indicators")
    def market_indicators(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: TimeframeLiteral = Query(default="1h"),
        limit: int = Query(default=250, ge=50, le=1000),
    ):
        try:
            return service.get_indicators(symbol, timeframe, limit=limit)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/api/data/export", response_class=PlainTextResponse)
    def export_csv(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: TimeframeLiteral = Query(default="1h"),
        limit: int = Query(default=1000, ge=50, le=5000),
    ):
        csv_text = service.export_dataset_csv(symbol, timeframe, limit=limit)
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{symbol}_{timeframe}_tradeformer.csv"'},
        )

    # ---- Models & Training ----
    @router.get("/api/models")
    def list_models(
        symbol: Optional[SymbolLiteral] = Query(default=None),
        timeframe: Optional[TimeframeLiteral] = Query(default=None),
    ):
        return service.list_models(symbol=symbol, timeframe=timeframe)

    @router.post("/api/models/train")
    def train_model(req: TrainModelRequest):
        cfg = TrainingConfig(**req.model_dump())
        try:
            return service.start_training(cfg, blocking=False)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/api/models/training-status")
    def training_status():
        return service.get_training_status()

    # ---- Predictions & Signals ----
    @router.post("/api/predictions/run")
    def run_prediction(req: PredictionRequest):
        try:
            return service.run_prediction(req.symbol, req.timeframe, req.model_key)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/api/predictions/history")
    def prediction_history(
        symbol: Optional[SymbolLiteral] = Query(default=None),
        timeframe: Optional[TimeframeLiteral] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ):
        return {"history": service.db.get_prediction_history(symbol=symbol, timeframe=timeframe, limit=limit)}

    # ---- Multi-Horizon (5m / 15m / 30m) 1-Minute Forecasting ----
    @router.post("/api/predictions/multi-horizon", response_model=MultiHorizonForecastResponse)
    def run_multi_horizon_prediction(req: MultiHorizonPredictRequest = MultiHorizonPredictRequest()):
        try:
            return service.run_multi_horizon_prediction(symbol=req.symbol)
        except MultiHorizonModelNotTrainedError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "MODEL_NOT_TRAINED", "message": str(exc)},
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Multi-horizon inference error: {exc}")

    @router.get("/api/predictions/multi-horizon/latest", response_model=MultiHorizonForecastResponse)
    def latest_multi_horizon_prediction(symbol: SymbolLiteral = Query(default="BTCUSDT")):
        latest = service.get_latest_multi_horizon_prediction(symbol=symbol)
        if latest is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "NO_FORECAST_YET",
                    "message": f"No multi-horizon forecast generated yet for {symbol}.",
                },
            )
        return latest

    @router.post("/api/models/multi-horizon/train")
    def train_multi_horizon(req: MultiHorizonTrainRequest = MultiHorizonTrainRequest()):
        cfg = MultiHorizonTrainingConfig(
            symbol=req.symbol,
            seq_len=req.seq_len,
            batch_size=req.batch_size,
            epochs=req.epochs,
            learning_rate=req.learning_rate,
            weight_decay=req.weight_decay,
            dropout=req.dropout,
            early_stopping_patience=req.early_stopping_patience,
            run_walk_forward=req.run_walk_forward,
        )
        try:
            return service.start_multi_horizon_training(cfg, candles=req.candles, blocking=False)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/api/models/multi-horizon/status", response_model=MultiHorizonStatusResponse)
    def multi_horizon_status(symbol: SymbolLiteral = Query(default="BTCUSDT")):
        return service.get_multi_horizon_status(symbol=symbol)

    @router.get("/api/models/multi-horizon/metrics", response_model=MultiHorizonMetricsResponse)
    def multi_horizon_metrics(symbol: SymbolLiteral = Query(default="BTCUSDT")):
        try:
            return service.get_multi_horizon_metrics(symbol=symbol)
        except MultiHorizonModelNotTrainedError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "MODEL_NOT_TRAINED", "message": str(exc)},
            )

    # ---- Market Regime ----
    @router.get("/api/regime/current")
    def regime_current(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: TimeframeLiteral = Query(default="1h"),
        model_key: ModelKeyLiteral = Query(default="hybrid_lstm"),
    ):
        return service.get_current_regime(symbol, timeframe, model_key)

    # ---- Risk Analysis ----
    @router.get("/api/risk/analysis")
    def risk_analysis(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: TimeframeLiteral = Query(default="1h"),
        model_key: ModelKeyLiteral = Query(default="hybrid_lstm"),
    ):
        try:
            return service.get_risk_analysis(symbol, timeframe, model_key)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---- Backtesting ----
    @router.post("/api/backtest/run")
    def run_backtest(req: BacktestRequest):
        bt_cfg = BacktestConfig(**req.model_dump())
        try:
            return service.run_backtest(bt_cfg)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/api/backtest/results")
    def backtest_results(limit: int = Query(default=20, ge=1, le=100)):
        return {"results": service.get_backtest_results(limit=limit)}

    # ---- Features & SHAP ----
    @router.get("/api/features/importance")
    def feature_importance(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: TimeframeLiteral = Query(default="1h"),
    ):
        try:
            return service.get_feature_importance_and_stats(symbol, timeframe)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---- Settings & System ----
    @router.get("/api/settings")
    def get_settings():
        return service.db.get_settings()

    @router.put("/api/settings")
    def update_settings(req: SettingsUpdateRequest):
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        return service.db.update_settings(updates)

    @router.get("/api/system/status")
    def system_status():
        return service.get_system_status(ws_connected=ws_manager.connected_to_binance)

    # ---- WebSocket Live Stream ----
    @router.websocket("/ws/market")
    async def market_ws(websocket: WebSocket):
        await ws_manager.connect_client(websocket)
        try:
            while True:
                # Keep connection alive; accept optional client pings
                await websocket.receive_text()
        except WebSocketDisconnect:
            ws_manager.disconnect_client(websocket)
        except Exception:
            ws_manager.disconnect_client(websocket)

    return router
