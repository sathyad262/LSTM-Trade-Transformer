"""Central orchestration service for TradeFormer AI."""

from __future__ import annotations

import io
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.backtesting.engine import BacktestConfig, run_historical_backtest
from app.config import SUPPORTED_SYMBOLS, SUPPORTED_TIMEFRAMES
from app.data.binance_client import BinanceDataClient
from app.database.model_lab_db import ModelLabDatabase
from app.database.sqlite_db import SQLiteDatabase
from app.features.indicators import MODEL_FEATURE_COLUMNS, compute_all_indicators, get_valid_model_dataframe
from app.features.selector import select_features_xgboost_shap
from app.models.factory import MODEL_CATALOG, list_model_specs
from app.prediction.multi_horizon_predictor import (
    MultiHorizonModelNotTrainedError,
    predict_multi_horizon,
)
from app.prediction.predictor import run_inference_on_candles
from app.prediction.verified_predictor import run_inference_on_verified_checkpoint
from app.preprocessing.pipeline import chronological_split_indices, clean_ohlcv_dataframe, compute_pacf_lookback
from app.risk.analyzer import analyze_market_risk
from app.trading.engine import generate_trading_signal
from app.training.train_multi_horizon import (
    MODEL_VERSION as MH_MODEL_VERSION,
    MultiHorizonStatusTracker,
    MultiHorizonTrainingConfig,
    load_saved_multi_horizon_metadata,
    train_multi_horizon_model,
)
from app.training.trainer import (
    TrainingConfig,
    TrainingStatusTracker,
    get_hardware_telemetry,
    train_and_evaluate_model,
)

logger = logging.getLogger(__name__)


def _sanitize_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records = df.replace([np.inf, -np.inf], np.nan).to_dict(orient="records")
    cleaned = []
    for row in records:
        item = {}
        for k, v in row.items():
            if isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v)):
                item[k] = None
            elif isinstance(v, (np.integer,)):
                item[k] = int(v)
            elif isinstance(v, (np.floating,)):
                item[k] = round(float(v), 6)
            elif isinstance(v, pd.Timestamp):
                item[k] = v.isoformat()
            else:
                item[k] = v
        cleaned.append(item)
    return cleaned


class PlatformService:
    """Coordinates market data, indicators, SHAP, training jobs, inference, signals, and backtests."""

    def __init__(self, db: SQLiteDatabase, binance: BinanceDataClient):
        self.db = db
        self.binance = binance
        self.lab_db = ModelLabDatabase(db)
        self.tracker = TrainingStatusTracker()
        self.mh_tracker = MultiHorizonStatusTracker()
        self._train_thread: Optional[threading.Thread] = None
        self._mh_train_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Market Data & Indicators
    # ------------------------------------------------------------------
    def get_market_overview(self, ws_prices: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        overview = self.binance.fetch_market_overview()
        if ws_prices:
            for t in overview.get("tickers", []):
                live = ws_prices.get(t["symbol"])
                if live and live.get("price"):
                    t["price"] = live["price"]
                    t["change_24h_pct"] = live.get("change_24h_pct", t["change_24h_pct"])
                    t["high_24h"] = live.get("high_24h", t["high_24h"])
                    t["low_24h"] = live.get("low_24h", t["low_24h"])
                    t["volume_24h"] = live.get("volume_24h", t["volume_24h"])
                    t["quote_volume_24h"] = live.get("quote_volume_24h", t["quote_volume_24h"])
                    t["live_ws"] = True
        return overview

    def get_klines(self, symbol: str, timeframe: str, limit: int = 300, refresh: bool = False) -> Dict[str, Any]:
        if refresh:
            self.binance.fetch_historical_klines(symbol, timeframe, total_candles=max(limit, 800))
        df, source = self.binance.ensure_candles(symbol, timeframe, min_candles=max(limit, 600), refresh_if_stale=refresh)
        tail = df.tail(limit).copy()
        return {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "data_source": source,
            "count": int(len(tail)),
            "candles": _sanitize_records(tail),
        }

    def get_indicators(self, symbol: str, timeframe: str, limit: int = 250) -> Dict[str, Any]:
        df, source = self.binance.ensure_candles(symbol, timeframe, min_candles=max(limit + 220, 600), refresh_if_stale=False)
        cleaned, clean_report = clean_ohlcv_dataframe(df)
        ind = compute_all_indicators(cleaned)
        tail = ind.tail(limit).copy()
        cols = [
            "open_time", "open", "high", "low", "close", "volume", "quote_volume", "num_trades",
            "log_return", "sma_20", "sma_50", "ema_9", "ema_21", "ema_50", "ema_200",
            "rsi_14", "macd", "macd_signal", "macd_hist", "stoch_k", "stoch_d",
            "atr_14", "atr_pct", "bb_upper", "bb_lower", "bb_width", "rolling_std_20",
            "obv", "vwap", "mfi_14", "volume_ma_20", "volume_change_pct",
        ]
        avail = [c for c in cols if c in tail.columns]
        latest_row = _sanitize_records(tail[avail].tail(1))[0] if not tail.empty else {}
        return {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "data_source": source,
            "clean_report": clean_report,
            "count": int(len(tail)),
            "latest": latest_row,
            "records": _sanitize_records(tail[avail]),
        }

    def get_feature_importance_and_stats(self, symbol: str, timeframe: str) -> Dict[str, Any]:
        df, source = self.binance.ensure_candles(symbol, timeframe, min_candles=700, refresh_if_stale=False)
        cleaned, clean_report = clean_ohlcv_dataframe(df)
        ind = compute_all_indicators(cleaned)
        valid = get_valid_model_dataframe(ind)
        train_end, _ = chronological_split_indices(len(valid) - 1, train_ratio=0.70, val_ratio=0.15)
        next_ret = np.log(valid["close"].shift(-1) / valid["close"]).iloc[:train_end]
        candidate_cols = [c for c in MODEL_FEATURE_COLUMNS if c in valid.columns]

        shap_res = select_features_xgboost_shap(valid.iloc[:train_end][candidate_cols], next_ret.values)
        pacf_res = compute_pacf_lookback(valid.iloc[:train_end]["log_return"].values)

        # Correlation matrix across top 12 features
        top_corr_cols = [r["feature"] for r in shap_res["rankings"][:12]]
        corr_df = valid[top_corr_cols].corr().fillna(0.0).round(3)
        corr_matrix = {
            "features": top_corr_cols,
            "values": corr_df.values.tolist(),
        }

        stats_cols = ["close", "volume", "log_return", "rsi_14", "atr_pct", "bb_width", "mfi_14"]
        avail_stats = [c for c in stats_cols if c in valid.columns]
        desc = valid[avail_stats].describe().T[["mean", "std", "min", "50%", "max"]].round(6)
        dataset_stats = [
            {
                "feature": idx,
                "mean": float(r["mean"]),
                "std": float(r["std"]),
                "min": float(r["min"]),
                "median": float(r["50%"]),
                "max": float(r["max"]),
            }
            for idx, r in desc.iterrows()
        ]

        return {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "data_source": source,
            "total_rows": int(len(valid)),
            "clean_report": clean_report,
            "shap": shap_res,
            "pacf": pacf_res,
            "correlation": corr_matrix,
            "dataset_stats": dataset_stats,
        }

    def export_dataset_csv(self, symbol: str, timeframe: str, limit: int = 1000) -> str:
        df, _ = self.binance.ensure_candles(symbol, timeframe, min_candles=max(limit, 500), refresh_if_stale=False)
        cleaned, _ = clean_ohlcv_dataframe(df)
        ind = compute_all_indicators(cleaned).tail(limit)
        buf = io.StringIO()
        ind.to_csv(buf, index=False)
        return buf.getvalue()

    # ------------------------------------------------------------------
    # Models & Training
    # ------------------------------------------------------------------
    def list_models(self, symbol: Optional[str] = None, timeframe: Optional[str] = None) -> Dict[str, Any]:
        specs = list_model_specs()
        runs = self.db.list_model_runs(symbol=symbol, timeframe=timeframe, limit=100)
        latest_by_key: Dict[str, Dict[str, Any]] = {}
        for r in runs:
            k = r["model_key"]
            if k not in latest_by_key and Path(r["checkpoint_path"]).exists():
                latest_by_key[k] = r

        enriched = []
        for sp in specs:
            run = latest_by_key.get(sp["key"])
            enriched.append(
                {
                    **sp,
                    "trained": run is not None,
                    "latest_run": run,
                }
            )
        return {"models": enriched, "runs": runs}

    def start_training(self, cfg: TrainingConfig, blocking: bool = False) -> Dict[str, Any]:
        if cfg.model_key not in MODEL_CATALOG:
            raise ValueError(f"Unsupported model_key: {cfg.model_key}")
        if self.tracker.get()["is_training"]:
            raise RuntimeError("A model training job is already running. Wait for completion.")

        def _worker():
            try:
                df, _ = self.binance.ensure_candles(cfg.symbol, cfg.timeframe, min_candles=900, refresh_if_stale=False)
                result = train_and_evaluate_model(df, cfg, tracker=self.tracker)
                run_id = self.db.save_model_run(result)
                self.tracker.update(latest_run_id=run_id)
            except Exception as exc:
                logger.exception("Training failed for %s %s %s", cfg.model_key, cfg.symbol, cfg.timeframe)
                self.tracker.update(
                    is_training=False,
                    status="failed",
                    error=str(exc),
                    message=f"Training failed: {exc}",
                )

        if blocking:
            _worker()
            return self.tracker.get()

        self._train_thread = threading.Thread(target=_worker, daemon=True)
        self._train_thread.start()
        return {"started": True, "status": self.tracker.get()}

    def get_training_status(self) -> Dict[str, Any]:
        return self.tracker.get()

    # ------------------------------------------------------------------
    # Predictions, Regime, Risk & Signals
    # ------------------------------------------------------------------
    def _ensure_trained_run(self, model_key: str, symbol: str, timeframe: str) -> Dict[str, Any]:
        # 1. Strictly resolve exact (symbol, model_key, timeframe) verified checkpoint from Model Lab Registry FIRST
        verified = self.lab_db.get_active_checkpoint(symbol, model_key, timeframe)
        if verified and Path(verified["checkpoint_dir"]).exists():
            return {"source": "verified_registry", "checkpoint_path": verified["checkpoint_dir"], "checkpoint": verified}

        # 2. Fallback ONLY to exact (symbol, model_key, timeframe) legacy model_runs (never cross-asset/timeframe/model)
        run = self.db.get_latest_model_run(model_key, symbol, timeframe)
        if run and Path(run["checkpoint_path"]).exists():
            return {"source": "legacy_model_runs", **run}

        raise FileNotFoundError(
            f"No verified trained checkpoint available for {model_key} on {symbol} ({timeframe}). "
            f"Please train this configuration in Model Lab."
        )

    def run_prediction(self, symbol: str, timeframe: str, model_key: str) -> Dict[str, Any]:
        run = self._ensure_trained_run(model_key, symbol, timeframe)
        df, source = self.binance.ensure_candles(symbol, timeframe, min_candles=700, refresh_if_stale=False)
        if run.get("source") == "verified_registry":
            pred = run_inference_on_verified_checkpoint(
                df, run["checkpoint_path"], eval_window=120, data_source=source
            )
        else:
            pred = run_inference_on_candles(df, run["checkpoint_path"], eval_window=120)
        settings = self.db.get_settings()
        sig = generate_trading_signal(pred, settings=settings)

        record = {
            **pred,
            "data_source": source,
            "signal": sig["signal"],
            "entry_price": sig["entry_price"],
            "stop_loss": sig["stop_loss"],
            "take_profit": sig["take_profit"],
            "position_size_pct": sig["position_size_pct"],
            "risk_reward_ratio": sig["risk_reward_ratio"],
            "risk_level": sig["risk_level"],
            "rationale": sig["rationale"],
            "paper_trading_only": True,
        }
        pred_id = self.db.save_prediction(record)
        record["id"] = pred_id
        return record

    def get_current_regime(self, symbol: str, timeframe: str, model_key: str = "hybrid_lstm") -> Dict[str, Any]:
        try:
            pred = self.run_prediction(symbol, timeframe, model_key)
            hist = pred.get("regime_history", [])
            counts = {"Bullish": 0, "Bearish": 0, "Sideways": 0}
            for h in hist:
                counts[h["regime"]] = counts.get(h["regime"], 0) + 1
            total = max(1, len(hist))
            distribution = [
                {"regime": k, "count": v, "pct": round(v / total * 100.0, 2)}
                for k, v in counts.items()
            ]
            return {
                "symbol": symbol.upper(),
                "timeframe": timeframe,
                "model_key": model_key,
                "model_trained": True,
                "current_regime": pred["regime"],
                "bullish_prob": pred["bullish_prob"],
                "bearish_prob": pred["bearish_prob"],
                "sideways_prob": pred["sideways_prob"],
                "confidence": pred["confidence"],
                "distribution": distribution,
                "history": hist,
            }
        except FileNotFoundError as exc:
            return {
                "symbol": symbol.upper(),
                "timeframe": timeframe,
                "model_key": model_key,
                "model_trained": False,
                "message": str(exc),
                "current_regime": "Untrained",
                "bullish_prob": 0.0,
                "bearish_prob": 0.0,
                "sideways_prob": 0.0,
                "confidence": 0.0,
                "distribution": [],
                "history": [],
            }

    def get_risk_analysis(self, symbol: str, timeframe: str, model_key: str = "hybrid_lstm") -> Dict[str, Any]:
        df, source = self.binance.ensure_candles(symbol, timeframe, min_candles=600, refresh_if_stale=False)
        settings = self.db.get_settings()
        pred = None
        model_trained = False
        try:
            run = self._ensure_trained_run(model_key, symbol, timeframe)
            pred = run_inference_on_candles(df, run["checkpoint_path"], eval_window=40)
            model_trained = True
        except FileNotFoundError:
            pass
        analysis = analyze_market_risk(df, model_prediction=pred, settings=settings)
        analysis.update(
            {
                "symbol": symbol.upper(),
                "timeframe": timeframe,
                "model_key": model_key,
                "model_trained": model_trained,
                "data_source": source,
            }
        )
        return analysis

    # ------------------------------------------------------------------
    # Backtesting
    # ------------------------------------------------------------------
    def run_backtest(self, bt_cfg: BacktestConfig) -> Dict[str, Any]:
        run = self._ensure_trained_run(bt_cfg.model_key, bt_cfg.symbol, bt_cfg.timeframe)
        df, source = self.binance.ensure_candles(bt_cfg.symbol, bt_cfg.timeframe, min_candles=900, refresh_if_stale=False)
        settings = self.db.get_settings()
        result = run_historical_backtest(df, run["checkpoint_path"], bt_cfg, trading_settings=settings)
        result["data_source"] = source
        bt_id = self.db.save_backtest_run(result)
        result["id"] = bt_id
        return result

    def get_backtest_results(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self.db.list_backtest_runs(limit=limit)

    # ------------------------------------------------------------------
    # System Status
    # ------------------------------------------------------------------
    def get_system_status(self, ws_connected: bool = False) -> Dict[str, Any]:
        hw = get_hardware_telemetry()
        binance_status = self.binance.ping()
        candle_counts = {
            sym: {tf: self.db.count_candles(sym, tf) for tf in SUPPORTED_TIMEFRAMES}
            for sym in SUPPORTED_SYMBOLS
        }
        trained_runs = self.db.list_model_runs(limit=50)
        return {
            "status": "operational",
            "hardware": hw,
            "binance_rest": binance_status,
            "binance_ws_connected": ws_connected,
            "supported_symbols": SUPPORTED_SYMBOLS,
            "supported_timeframes": SUPPORTED_TIMEFRAMES,
            "candle_counts": candle_counts,
            "trained_model_runs": len(trained_runs),
            "training_active": self.tracker.get()["is_training"],
            "multi_horizon_ready": load_saved_multi_horizon_metadata("BTCUSDT") is not None,
            "paper_trading_only": True,
        }

    # ------------------------------------------------------------------
    # Multi-Horizon (5m / 15m / 30m) 1-Minute Forecasting
    # ------------------------------------------------------------------
    def start_multi_horizon_training(
        self, cfg: MultiHorizonTrainingConfig, candles: int = 2500, blocking: bool = False
    ) -> Dict[str, Any]:
        if self.mh_tracker.get()["is_training"]:
            raise RuntimeError("A multi-horizon training job is already in progress.")

        def _worker():
            try:
                self.mh_tracker.update(
                    is_training=True,
                    status="downloading_1m_data",
                    symbol=cfg.symbol.upper(),
                    epoch=0,
                    total_epochs=cfg.epochs,
                    progress_pct=2.0,
                    error=None,
                    message=f"Downloading {candles} historical 1-minute Binance candles for {cfg.symbol}...",
                )
                self.binance.fetch_historical_klines(cfg.symbol, "1m", total_candles=candles)
                df_1m = self.db.get_candles_df(cfg.symbol, "1m", closed_only=True)
                train_multi_horizon_model(df_1m, cfg, tracker=self.mh_tracker)
            except Exception as exc:
                logger.exception("Multi-horizon training failed for %s", cfg.symbol)
                self.mh_tracker.update(
                    is_training=False,
                    status="failed",
                    error=str(exc),
                    message=f"Multi-horizon training failed: {exc}",
                )

        if blocking:
            _worker()
            return self.get_multi_horizon_status(cfg.symbol)

        self._mh_train_thread = threading.Thread(target=_worker, daemon=True)
        self._mh_train_thread.start()
        return {"started": True, "status": self.get_multi_horizon_status(cfg.symbol)}

    def get_multi_horizon_status(self, symbol: str = "BTCUSDT") -> Dict[str, Any]:
        symbol = symbol.upper()
        live = self.mh_tracker.get()
        saved = load_saved_multi_horizon_metadata(symbol)
        model_available = saved is not None

        if live["is_training"] and live["symbol"] == symbol:
            return {
                "symbol": symbol,
                "model_available": model_available,
                "is_training": True,
                "status": live["status"],
                "epoch": live["epoch"],
                "total_epochs": live["total_epochs"],
                "progress_pct": live["progress_pct"],
                "training_loss": live["training_loss"],
                "validation_loss": live["validation_loss"],
                "best_val_loss": live["best_val_loss"],
                "last_trained_at": saved["training"]["trained_at"] if saved else live["last_trained_at"],
                "device": live["device"],
                "model_version": live["model_version"],
                "message": live["message"],
                "error": live["error"],
            }

        if saved is not None:
            tr = saved["training"]
            return {
                "symbol": symbol,
                "model_available": True,
                "is_training": False,
                "status": "READY",
                "epoch": tr["epochs_trained"],
                "total_epochs": tr["epochs_configured"],
                "progress_pct": 100.0,
                "training_loss": tr.get("final_train_loss"),
                "validation_loss": tr.get("final_val_loss"),
                "best_val_loss": tr.get("best_val_loss"),
                "last_trained_at": tr.get("trained_at"),
                "device": tr.get("device", str(get_hardware_telemetry()["device"])),
                "model_version": saved.get("model_version", MH_MODEL_VERSION),
                "message": f"Multi-horizon 1m model ready for {symbol}",
                "error": None,
            }

        return {
            "symbol": symbol,
            "model_available": False,
            "is_training": False,
            "status": "NOT_TRAINED",
            "epoch": 0,
            "total_epochs": 0,
            "progress_pct": 0.0,
            "training_loss": None,
            "validation_loss": None,
            "best_val_loss": None,
            "last_trained_at": None,
            "device": str(get_hardware_telemetry()["device"]),
            "model_version": MH_MODEL_VERSION,
            "message": f"Multi-horizon 1m model is not trained yet for {symbol}.",
            "error": live["error"] if live["symbol"] == symbol else None,
        }

    def get_multi_horizon_metrics(self, symbol: str = "BTCUSDT") -> Dict[str, Any]:
        symbol = symbol.upper()
        saved = load_saved_multi_horizon_metadata(symbol)
        if saved is None:
            raise MultiHorizonModelNotTrainedError(
                f"No trained multi-horizon 1m model found for {symbol}."
            )
        tr = saved["training"]
        m = saved["metrics"]
        return {
            "symbol": symbol,
            "model_name": saved["model_name"],
            "model_version": saved.get("model_version", MH_MODEL_VERSION),
            "data_timeframe": saved.get("data_timeframe", "1m"),
            "trained_at": tr.get("trained_at"),
            "device": tr.get("device", "cpu"),
            "validation": m.get("validation", {}),
            "test": m.get("test", {}),
            "walk_forward": m.get("walk_forward"),
            "training_summary": tr,
        }

    def run_multi_horizon_prediction(self, symbol: str = "BTCUSDT") -> Dict[str, Any]:
        return predict_multi_horizon(symbol=symbol, db=self.db, binance=self.binance)

    def get_latest_multi_horizon_prediction(self, symbol: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return self.db.get_latest_multi_horizon_forecast(symbol=symbol)
