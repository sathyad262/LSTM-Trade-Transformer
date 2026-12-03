"""SQLite database management for OHLCV candles, models, predictions, signals, backtests, and settings."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.config import DATABASE_PATH


class SQLiteDatabase:
    """Thread-safe SQLite database wrapper with duplicate-free OHLCV storage."""

    def __init__(self, db_path: Path | str = DATABASE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def connect(self):
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ohlcv_candles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    open_time INTEGER NOT NULL,
                    close_time INTEGER NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    quote_volume REAL NOT NULL,
                    num_trades INTEGER NOT NULL,
                    is_closed INTEGER NOT NULL DEFAULT 1,
                    data_source TEXT NOT NULL DEFAULT 'binance',
                    UNIQUE(symbol, timeframe, open_time)
                );

                CREATE INDEX IF NOT EXISTS idx_ohlcv_lookup
                ON ohlcv_candles(symbol, timeframe, open_time);

                CREATE TABLE IF NOT EXISTS model_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_key TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    checkpoint_path TEXT NOT NULL,
                    lookback INTEGER NOT NULL,
                    lookback_mode TEXT NOT NULL,
                    epochs_trained INTEGER NOT NULL,
                    best_val_loss REAL NOT NULL,
                    metrics_json TEXT NOT NULL,
                    history_json TEXT NOT NULL,
                    selected_features_json TEXT NOT NULL,
                    shap_importance_json TEXT NOT NULL,
                    walk_forward_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    candle_time INTEGER NOT NULL,
                    current_price REAL NOT NULL,
                    predicted_log_return REAL NOT NULL,
                    predicted_price REAL NOT NULL,
                    expected_pct_change REAL NOT NULL,
                    regime TEXT NOT NULL,
                    bullish_prob REAL NOT NULL,
                    bearish_prob REAL NOT NULL,
                    sideways_prob REAL NOT NULL,
                    confidence REAL NOT NULL,
                    predicted_volatility REAL NOT NULL,
                    volatility_class TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    signal TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    position_size_pct REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS backtest_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    initial_capital REAL NOT NULL,
                    fee_rate REAL NOT NULL,
                    slippage_rate REAL NOT NULL,
                    metrics_json TEXT NOT NULL,
                    equity_curve_json TEXT NOT NULL,
                    trades_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS multi_horizon_forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    input_timeframe TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    reference_price REAL NOT NULL,
                    reference_timestamp TEXT NOT NULL,
                    forecast_generated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # OHLCV Operations
    # ------------------------------------------------------------------
    def upsert_candles(self, symbol: str, timeframe: str, candles: List[Dict[str, Any]], data_source: str = "binance") -> int:
        if not candles:
            return 0
        rows = [
            (
                symbol.upper(),
                timeframe,
                int(c["open_time"]),
                int(c["close_time"]),
                float(c["open"]),
                float(c["high"]),
                float(c["low"]),
                float(c["close"]),
                float(c["volume"]),
                float(c.get("quote_volume", 0.0)),
                int(c.get("num_trades", 0)),
                int(c.get("is_closed", 1)),
                data_source,
            )
            for c in candles
        ]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO ohlcv_candles (
                    symbol, timeframe, open_time, close_time,
                    open, high, low, close, volume, quote_volume, num_trades,
                    is_closed, data_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe, open_time) DO UPDATE SET
                    close_time = excluded.close_time,
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume,
                    quote_volume = excluded.quote_volume,
                    num_trades = excluded.num_trades,
                    is_closed = excluded.is_closed,
                    data_source = excluded.data_source
                """,
                rows,
            )
        return len(rows)

    def get_candles_df(
        self,
        symbol: str,
        timeframe: str,
        limit: Optional[int] = None,
        closed_only: bool = True,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> pd.DataFrame:
        clauses = ["symbol = ?", "timeframe = ?"]
        params: List[Any] = [symbol.upper(), timeframe]
        if closed_only:
            clauses.append("is_closed = 1")
        if start_time is not None:
            clauses.append("open_time >= ?")
            params.append(int(start_time))
        if end_time is not None:
            clauses.append("open_time <= ?")
            params.append(int(end_time))

        where_sql = " AND ".join(clauses)
        if limit is not None:
            query = f"""
                SELECT * FROM (
                    SELECT open_time, close_time, open, high, low, close,
                           volume, quote_volume, num_trades, is_closed, data_source
                    FROM ohlcv_candles
                    WHERE {where_sql}
                    ORDER BY open_time DESC
                    LIMIT ?
                ) sub ORDER BY open_time ASC
            """
            params.append(int(limit))
        else:
            query = f"""
                SELECT open_time, close_time, open, high, low, close,
                       volume, quote_volume, num_trades, is_closed, data_source
                FROM ohlcv_candles
                WHERE {where_sql}
                ORDER BY open_time ASC
            """

        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "open_time", "close_time", "open", "high", "low", "close",
                    "volume", "quote_volume", "num_trades", "is_closed", "data_source",
                ]
            )
        df = pd.DataFrame([dict(r) for r in rows])
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        return df

    def count_candles(self, symbol: str, timeframe: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM ohlcv_candles WHERE symbol = ? AND timeframe = ? AND is_closed = 1",
                (symbol.upper(), timeframe),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_latest_open_time(self, symbol: str, timeframe: str) -> Optional[int]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT MAX(open_time) AS max_t FROM ohlcv_candles WHERE symbol = ? AND timeframe = ? AND is_closed = 1",
                (symbol.upper(), timeframe),
            ).fetchone()
        return int(row["max_t"]) if row and row["max_t"] is not None else None

    # ------------------------------------------------------------------
    # Model Runs
    # ------------------------------------------------------------------
    def save_model_run(self, payload: Dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_runs (
                    model_key, model_name, symbol, timeframe, checkpoint_path,
                    lookback, lookback_mode, epochs_trained, best_val_loss,
                    metrics_json, history_json, selected_features_json,
                    shap_importance_json, walk_forward_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["model_key"],
                    payload["model_name"],
                    payload["symbol"].upper(),
                    payload["timeframe"],
                    payload["checkpoint_path"],
                    int(payload["lookback"]),
                    payload["lookback_mode"],
                    int(payload["epochs_trained"]),
                    float(payload["best_val_loss"]),
                    json.dumps(payload["metrics"]),
                    json.dumps(payload["history"]),
                    json.dumps(payload["selected_features"]),
                    json.dumps(payload["shap_importance"]),
                    json.dumps(payload.get("walk_forward")) if payload.get("walk_forward") is not None else None,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_model_runs(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM model_runs {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["metrics"] = json.loads(item.pop("metrics_json"))
            item["history"] = json.loads(item.pop("history_json"))
            item["selected_features"] = json.loads(item.pop("selected_features_json"))
            item["shap_importance"] = json.loads(item.pop("shap_importance_json"))
            wf = item.pop("walk_forward_json")
            item["walk_forward"] = json.loads(wf) if wf else None
            results.append(item)
        return results

    def get_latest_model_run(
        self, model_key: str, symbol: str, timeframe: str
    ) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM model_runs
                WHERE model_key = ? AND symbol = ? AND timeframe = ?
                ORDER BY id DESC LIMIT 1
                """,
                (model_key, symbol.upper(), timeframe),
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["metrics"] = json.loads(item.pop("metrics_json"))
        item["history"] = json.loads(item.pop("history_json"))
        item["selected_features"] = json.loads(item.pop("selected_features_json"))
        item["shap_importance"] = json.loads(item.pop("shap_importance_json"))
        wf = item.pop("walk_forward_json")
        item["walk_forward"] = json.loads(wf) if wf else None
        return item

    # ------------------------------------------------------------------
    # Predictions & Signals
    # ------------------------------------------------------------------
    def save_prediction(self, pred: Dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    symbol, timeframe, model_key, candle_time,
                    current_price, predicted_log_return, predicted_price, expected_pct_change,
                    regime, bullish_prob, bearish_prob, sideways_prob, confidence,
                    predicted_volatility, volatility_class, risk_score,
                    signal, entry_price, stop_loss, take_profit, position_size_pct, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pred["symbol"].upper(),
                    pred["timeframe"],
                    pred["model_key"],
                    int(pred["candle_time"]),
                    float(pred["current_price"]),
                    float(pred["predicted_log_return"]),
                    float(pred["predicted_price"]),
                    float(pred["expected_pct_change"]),
                    pred["regime"],
                    float(pred["bullish_prob"]),
                    float(pred["bearish_prob"]),
                    float(pred["sideways_prob"]),
                    float(pred["confidence"]),
                    float(pred["predicted_volatility"]),
                    pred["volatility_class"],
                    float(pred["risk_score"]),
                    pred["signal"],
                    float(pred["entry_price"]),
                    float(pred["stop_loss"]),
                    float(pred["take_profit"]),
                    float(pred["position_size_pct"]),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_prediction_history(
        self, symbol: Optional[str] = None, timeframe: Optional[str] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM predictions {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Backtest Runs
    # ------------------------------------------------------------------
    def save_backtest_run(self, payload: Dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO backtest_runs (
                    symbol, timeframe, model_key, initial_capital, fee_rate, slippage_rate,
                    metrics_json, equity_curve_json, trades_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["symbol"].upper(),
                    payload["timeframe"],
                    payload["model_key"],
                    float(payload["initial_capital"]),
                    float(payload["fee_rate"]),
                    float(payload["slippage_rate"]),
                    json.dumps(payload["metrics"]),
                    json.dumps(payload["equity_curve"]),
                    json.dumps(payload["trades"]),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_backtest_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM backtest_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["metrics"] = json.loads(item.pop("metrics_json"))
            item["equity_curve"] = json.loads(item.pop("equity_curve_json"))
            item["trades"] = json.loads(item.pop("trades_json"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # App Settings
    # ------------------------------------------------------------------
    def get_settings(self) -> Dict[str, Any]:
        defaults = {
            "default_symbol": "BTCUSDT",
            "default_timeframe": "1h",
            "default_model": "hybrid_lstm",
            "buy_return_threshold": 0.001,
            "sell_return_threshold": -0.001,
            "min_regime_probability": 0.45,
            "max_risk_score": 72.0,
            "risk_per_trade_pct": 1.5,
            "max_position_exposure_pct": 25.0,
            "max_drawdown_pct": 15.0,
            "stop_loss_atr_mult": 1.5,
            "take_profit_atr_mult": 2.5,
            "paper_trading_only": True,
        }
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        for r in rows:
            defaults[r["key"]] = json.loads(r["value_json"])
        return defaults

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            for k, v in updates.items():
                conn.execute(
                    """
                    INSERT INTO app_settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (k, json.dumps(v), now),
                )
        return self.get_settings()

    # ------------------------------------------------------------------
    # Multi-Horizon Forecasts (5m / 15m / 30m)
    # ------------------------------------------------------------------
    def save_multi_horizon_forecast(self, payload: Dict[str, Any]) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO multi_horizon_forecasts (
                    symbol, input_timeframe, model_name,
                    reference_price, reference_timestamp, forecast_generated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["symbol"].upper(),
                    payload["input_timeframe"],
                    payload["model"],
                    float(payload["reference_price"]),
                    payload["reference_timestamp"],
                    payload["forecast_generated_at"],
                    json.dumps(payload),
                ),
            )
            return int(cur.lastrowid)

    def get_latest_multi_horizon_forecast(self, symbol: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            if symbol:
                row = conn.execute(
                    """
                    SELECT payload_json FROM multi_horizon_forecasts
                    WHERE symbol = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (symbol.upper(),),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT payload_json FROM multi_horizon_forecasts ORDER BY id DESC LIMIT 1"
                ).fetchone()
        return json.loads(row["payload_json"]) if row else None
