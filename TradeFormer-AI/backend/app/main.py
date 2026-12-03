"""FastAPI application entrypoint for TradeFormer AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.model_lab_routes import create_model_lab_router
from app.api.routes import create_api_router
from app.config import CORS_ORIGINS, DATABASE_PATH
from app.data.binance_client import BinanceDataClient
from app.data.ws_manager import MarketWebSocketManager
from app.database.sqlite_db import SQLiteDatabase
from app.services.model_lab_service import ModelLabService
from app.services.platform_service import PlatformService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def create_app(db_path=DATABASE_PATH, start_ws: bool = True) -> FastAPI:
    db = SQLiteDatabase(db_path=db_path)
    binance = BinanceDataClient(db=db)
    ws_manager = MarketWebSocketManager(db=db)
    service = PlatformService(db=db, binance=binance)
    model_lab_service = ModelLabService(db=db, binance=binance)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_ws:
            await ws_manager.start()
        try:
            yield
        finally:
            if start_ws:
                await ws_manager.stop()

    app = FastAPI(
        title="LSTM Trade Transformer API",
        description=(
            "A Hybrid Transformer-LSTM-GRU Framework for Cryptocurrency Market Regime "
            "Classification, Price Movement Prediction and Risk-Aware Algorithmic Trading."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS + ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.db = db
    app.state.binance = binance
    app.state.ws_manager = ws_manager
    app.state.service = service
    app.state.model_lab_service = model_lab_service

    app.include_router(create_api_router(service, ws_manager))
    app.include_router(create_model_lab_router(model_lab_service))

    @app.get("/")
    def root():
        return {
            "platform": "LSTM Trade Transformer",
            "version": "1.0.0",
            "docs": "/docs",
            "status_endpoint": "/api/system/status",
        }

    return app


app = create_app()
