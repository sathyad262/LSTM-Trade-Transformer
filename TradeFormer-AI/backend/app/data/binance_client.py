"""Binance public REST market data client with pagination, retries, and labelled sample fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import websockets

from app.config import (
    ALL_SUPPORTED_TIMEFRAMES,
    BINANCE_FALLBACK_REST_URL,
    BINANCE_REST_BASE_URL,
    BINANCE_WS_BASE_URL,
    SUPPORTED_SYMBOLS,
    TIMEFRAME_MS,
)
from app.database.sqlite_db import SQLiteDatabase

logger = logging.getLogger(__name__)


class BinanceDataClient:
    """Public Binance market-data client (no private credentials required)."""

    def __init__(self, db: SQLiteDatabase, timeout: float = 12.0):
        self.db = db
        self.timeout = timeout
        self.base_urls = [BINANCE_REST_BASE_URL, BINANCE_FALLBACK_REST_URL]
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "TradeFormer-AI/1.0"})
        self._offline_until: float = 0.0
        self.last_status: Dict[str, Any] = {
            "connected": False,
            "mode": "uninitialized",
            "endpoint": None,
            "last_error": None,
        }

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None, retries: int = 2) -> Any:
        now = time.time()
        if now < self._offline_until:
            raise ConnectionError("Binance REST API in offline cooldown; using local SQLite/sample data")

        last_exc: Optional[Exception] = None
        for base_url in self.base_urls:
            url = f"{base_url}{path}"
            for attempt in range(retries):
                try:
                    resp = self.session.get(url, params=params, timeout=self.timeout)
                    if resp.status_code in (429, 418):
                        retry_after = float(resp.headers.get("Retry-After", 1.5 * (attempt + 1)))
                        logger.warning("Binance rate limit (%s). Backing off %.1fs.", resp.status_code, retry_after)
                        time.sleep(min(retry_after, 10.0))
                        continue
                    resp.raise_for_status()
                    self._offline_until = 0.0
                    self.last_status = {
                        "connected": True,
                        "mode": "binance_live",
                        "endpoint": base_url,
                        "last_error": None,
                    }
                    return resp.json()
                except Exception as exc:
                    last_exc = exc
                    if attempt < retries - 1:
                        time.sleep(0.4 * (attempt + 1))
        self._offline_until = time.time() + 60.0
        self.last_status = {
            "connected": False,
            "mode": "historical_sample_fallback",
            "endpoint": None,
            "last_error": str(last_exc),
        }
        raise ConnectionError(f"Binance REST API unreachable ({last_exc})")

    def ping(self) -> Dict[str, Any]:
        try:
            self._get("/api/v3/ping", retries=1)
            return dict(self.last_status)
        except Exception as exc:
            return {
                "connected": False,
                "mode": "historical_sample_fallback",
                "endpoint": None,
                "last_error": str(exc),
            }

    @staticmethod
    def _parse_kline(raw: List[Any], now_ms: int) -> Dict[str, Any]:
        close_time = int(raw[6])
        return {
            "open_time": int(raw[0]),
            "open": float(raw[1]),
            "high": float(raw[2]),
            "low": float(raw[3]),
            "close": float(raw[4]),
            "volume": float(raw[5]),
            "close_time": close_time,
            "quote_volume": float(raw[7]),
            "num_trades": int(raw[8]),
            "is_closed": 1 if close_time <= now_ms else 0,
        }

    def fetch_historical_klines(
        self,
        symbol: str,
        timeframe: str,
        total_candles: int = 1200,
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Download historical OHLCV candles via paginated Binance /api/v3/klines requests."""
        symbol = symbol.upper()
        if symbol not in SUPPORTED_SYMBOLS:
            raise ValueError(f"Unsupported symbol: {symbol}. Choose from {SUPPORTED_SYMBOLS}")
        if timeframe not in ALL_SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe: {timeframe}. Choose from {ALL_SUPPORTED_TIMEFRAMES}")

        step_ms = TIMEFRAME_MS[timeframe]
        now_ms = int(time.time() * 1000)
        target_end = end_time_ms or now_ms
        target_start = start_time_ms or (target_end - total_candles * step_ms)

        collected: Dict[int, Dict[str, Any]] = {}
        cursor = target_start

        try:
            while cursor < target_end and len(collected) < total_candles + 50:
                params = {
                    "symbol": symbol,
                    "interval": timeframe,
                    "startTime": int(cursor),
                    "endTime": int(target_end),
                    "limit": 1000,
                }
                batch = self._get("/api/v3/klines", params=params)
                if not batch:
                    break
                for row in batch:
                    candle = self._parse_kline(row, now_ms)
                    collected[candle["open_time"]] = candle
                last_open = int(batch[-1][0])
                if last_open + step_ms <= cursor:
                    break
                cursor = last_open + step_ms
                if len(batch) < 1000:
                    break
                time.sleep(0.12)

            candles = sorted(collected.values(), key=lambda c: c["open_time"])
            if candles:
                self.db.upsert_candles(symbol, timeframe, candles, data_source="binance")
                return candles, "binance"
        except Exception as exc:
            logger.warning("Binance klines download failed for %s %s: %s", symbol, timeframe, exc)

        # Fallback: check existing SQLite records first
        existing = self.db.get_candles_df(symbol, timeframe, limit=total_candles, closed_only=True)
        if len(existing) >= min(300, total_candles):
            source = str(existing["data_source"].iloc[-1])
            return existing.to_dict(orient="records"), source

        # Clearly labelled deterministic sample historical data if offline & DB empty
        sample = self._generate_labelled_sample_data(symbol, timeframe, count=max(total_candles, 600))
        self.db.upsert_candles(symbol, timeframe, sample, data_source="historical_sample_mode")
        return sample, "historical_sample_mode"

    def ensure_candles(
        self, symbol: str, timeframe: str, min_candles: int = 800, refresh_if_stale: bool = True
    ) -> Tuple[Any, str]:
        """Ensure SQLite has at least `min_candles` closed candles and sync recent bars."""
        symbol = symbol.upper()
        count = self.db.count_candles(symbol, timeframe)
        latest = self.db.get_latest_open_time(symbol, timeframe)
        now_ms = int(time.time() * 1000)
        step_ms = TIMEFRAME_MS[timeframe]

        if count < min_candles:
            self.fetch_historical_klines(symbol, timeframe, total_candles=min_candles)
        elif refresh_if_stale and latest is not None and (now_ms - latest) > step_ms * 2:
            try:
                self.fetch_historical_klines(
                    symbol, timeframe, total_candles=500, start_time_ms=latest - step_ms
                )
            except Exception as exc:
                logger.warning("Incremental sync skipped for %s %s: %s", symbol, timeframe, exc)

        df = self.db.get_candles_df(symbol, timeframe, closed_only=True)
        source = str(df["data_source"].iloc[-1]) if not df.empty else "unavailable"
        return df, source

    def fetch_latest_klines(
        self,
        symbol: str = "BTCUSDT",
        timeframe: str = "1m",
        limit: int = 120,
        closed_only: bool = True,
    ) -> Tuple[pd.DataFrame, str]:
        """Fetch latest klines from Binance (up to 1000) and persist completed candles into SQLite."""
        symbol = symbol.upper()
        if symbol not in SUPPORTED_SYMBOLS:
            raise ValueError(f"Unsupported symbol: {symbol}")
        if timeframe not in ALL_SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        now_ms = int(time.time() * 1000)
        try:
            raw = self._get(
                "/api/v3/klines",
                params={"symbol": symbol, "interval": timeframe, "limit": min(max(limit + 2, 10), 1000)},
            )
            candles = [self._parse_kline(r, now_ms) for r in raw]
            if closed_only:
                candles = [c for c in candles if c["is_closed"] == 1]
            candles.sort(key=lambda c: c["open_time"])
            if candles:
                self.db.upsert_candles(symbol, timeframe, candles, data_source="binance")
            df = self.db.get_candles_df(symbol, timeframe, limit=limit, closed_only=closed_only)
            return df, "binance"
        except Exception as exc:
            logger.warning("fetch_latest_klines fallback for %s %s: %s", symbol, timeframe, exc)
            df = self.db.get_candles_df(symbol, timeframe, limit=limit, closed_only=closed_only)
            if len(df) >= min(limit, 80):
                source = str(df["data_source"].iloc[-1])
                return df, source
            sample = self._generate_labelled_sample_data(symbol, timeframe, count=max(limit, 400))
            self.db.upsert_candles(symbol, timeframe, sample, data_source="historical_sample_mode")
            df = self.db.get_candles_df(symbol, timeframe, limit=limit, closed_only=closed_only)
            return df, "historical_sample_mode"

    def get_latest_completed_candle(
        self, symbol: str = "BTCUSDT", timeframe: str = "1m"
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Return the most recent closed candle (never returns an incomplete forming candle)."""
        df, source = self.fetch_latest_klines(symbol=symbol, timeframe=timeframe, limit=5, closed_only=True)
        if df.empty:
            return None, source
        row = df.iloc[-1].to_dict()
        row.pop("timestamp", None)
        return row, source

    @staticmethod
    def validate_market_data(df: pd.DataFrame, timeframe: str = "1m") -> Dict[str, Any]:
        """Validate OHLCV integrity: chronological order, duplicates, invalid prices, and missing candle gaps."""
        step_ms = TIMEFRAME_MS.get(timeframe, 60_000)
        if df.empty:
            return {
                "valid": False,
                "row_count": 0,
                "duplicate_timestamps": 0,
                "missing_candles": 0,
                "invalid_ohlcv_rows": 0,
                "is_chronological": False,
                "issues": ["DataFrame is empty"],
            }

        open_times = df["open_time"].astype(np.int64).values
        is_chronological = bool(np.all(np.diff(open_times) >= 0)) if len(open_times) > 1 else True
        duplicate_timestamps = int(len(open_times) - len(np.unique(open_times)))

        sorted_times = np.sort(np.unique(open_times))
        missing_candles = 0
        if len(sorted_times) > 1:
            diffs = np.diff(sorted_times)
            gaps = diffs[diffs > step_ms]
            missing_candles = int(np.sum((gaps // step_ms) - 1))

        invalid_mask = (
            (df["open"] <= 0)
            | (df["high"] <= 0)
            | (df["low"] <= 0)
            | (df["close"] <= 0)
            | (df["high"] < df["low"])
            | (df["volume"] < 0)
            | df[["open", "high", "low", "close", "volume"]].isna().any(axis=1)
        )
        invalid_rows = int(invalid_mask.sum())

        issues: List[str] = []
        if not is_chronological:
            issues.append("Candles are not sorted chronologically")
        if duplicate_timestamps > 0:
            issues.append(f"Found {duplicate_timestamps} duplicate timestamps")
        if invalid_rows > 0:
            issues.append(f"Found {invalid_rows} invalid OHLCV rows")
        if missing_candles > 0:
            issues.append(f"Detected {missing_candles} missing {timeframe} candle gaps")

        return {
            "valid": len(issues) == 0 or (invalid_rows == 0 and duplicate_timestamps == 0 and is_chronological),
            "row_count": int(len(df)),
            "duplicate_timestamps": duplicate_timestamps,
            "missing_candles": missing_candles,
            "invalid_ohlcv_rows": invalid_rows,
            "is_chronological": is_chronological,
            "issues": issues,
        }

    async def stream_market_data(
        self,
        symbol: str = "BTCUSDT",
        timeframe: str = "1m",
        on_candle: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Auto-reconnecting Binance WebSocket kline stream yielding normalized candle updates."""
        symbol = symbol.upper()
        ws_url = f"{BINANCE_WS_BASE_URL}/{symbol.lower()}@kline_{timeframe}"
        backoff = 2.0
        while True:
            try:
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20, open_timeout=10) as ws:
                    backoff = 2.0
                    async for raw_msg in ws:
                        data = json.loads(raw_msg)
                        k = data.get("k", {})
                        is_closed = bool(k.get("x", False))
                        candle = {
                            "open_time": int(k.get("t", 0)),
                            "close_time": int(k.get("T", 0)),
                            "open": float(k.get("o", 0.0)),
                            "high": float(k.get("h", 0.0)),
                            "low": float(k.get("l", 0.0)),
                            "close": float(k.get("c", 0.0)),
                            "volume": float(k.get("v", 0.0)),
                            "quote_volume": float(k.get("q", 0.0)),
                            "num_trades": int(k.get("n", 0)),
                            "is_closed": 1 if is_closed else 0,
                        }
                        if is_closed:
                            self.db.upsert_candles(symbol, timeframe, [candle], data_source="binance")
                        if on_candle:
                            on_candle(candle)
                        yield candle
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("stream_market_data disconnected for %s %s (%s). Reconnecting in %.1fs...", symbol, timeframe, exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.8, 30.0)

    def fetch_market_overview(self) -> Dict[str, Any]:
        """Fetch 24h ticker statistics for BTCUSDT, ETHUSDT, SOLUSDT."""
        tickers = []
        source = "binance"
        try:
            params = {"symbols": '["BTCUSDT","ETHUSDT","SOLUSDT"]'}
            data = self._get("/api/v3/ticker/24hr", params=params)
            by_sym = {row["symbol"]: row for row in data}
            for sym in SUPPORTED_SYMBOLS:
                row = by_sym.get(sym)
                if not row:
                    continue
                tickers.append(
                    {
                        "symbol": sym,
                        "price": float(row["lastPrice"]),
                        "change_24h_pct": float(row["priceChangePercent"]),
                        "change_24h_abs": float(row["priceChange"]),
                        "high_24h": float(row["highPrice"]),
                        "low_24h": float(row["lowPrice"]),
                        "volume_24h": float(row["volume"]),
                        "quote_volume_24h": float(row["quoteVolume"]),
                        "num_trades_24h": int(row["count"]),
                        "data_source": "binance",
                    }
                )
            return {"tickers": tickers, "data_source": source, "status": dict(self.last_status)}
        except Exception as exc:
            logger.warning("24h ticker fallback triggered: %s", exc)
            source = "historical_sample_mode"
            for sym in SUPPORTED_SYMBOLS:
                df, src = self.ensure_candles(sym, "1h", min_candles=400, refresh_if_stale=False)
                if len(df) >= 25:
                    last_24 = df.tail(24)
                    last_price = float(last_24["close"].iloc[-1])
                    prev_price = float(last_24["close"].iloc[0])
                    pct = ((last_price - prev_price) / prev_price) * 100.0 if prev_price else 0.0
                    tickers.append(
                        {
                            "symbol": sym,
                            "price": last_price,
                            "change_24h_pct": round(pct, 2),
                            "change_24h_abs": round(last_price - prev_price, 2),
                            "high_24h": float(last_24["high"].max()),
                            "low_24h": float(last_24["low"].min()),
                            "volume_24h": float(last_24["volume"].sum()),
                            "quote_volume_24h": float(last_24["quote_volume"].sum()),
                            "num_trades_24h": int(last_24["num_trades"].sum()),
                            "data_source": src,
                        }
                    )
            return {"tickers": tickers, "data_source": source, "status": dict(self.last_status)}

    @staticmethod
    def _generate_labelled_sample_data(symbol: str, timeframe: str, count: int = 800) -> List[Dict[str, Any]]:
        """Deterministic regime-switching GBM sample data used ONLY when Binance is unreachable."""
        seed_map = {"BTCUSDT": 101, "ETHUSDT": 202, "SOLUSDT": 303}
        base_price_map = {"BTCUSDT": 68000.0, "ETHUSDT": 3400.0, "SOLUSDT": 165.0}
        rng = np.random.default_rng(seed_map.get(symbol, 42) + hash(timeframe) % 97)

        step_ms = TIMEFRAME_MS[timeframe]
        now_ms = int(time.time() * 1000)
        end_aligned = (now_ms // step_ms) * step_ms - step_ms
        start_ms = end_aligned - (count - 1) * step_ms

        scale_factor = math.sqrt(step_ms / TIMEFRAME_MS["1h"])
        price = base_price_map.get(symbol, 1000.0)
        regime_len = 0
        drift = 0.0003
        vol = 0.009 * scale_factor

        candles: List[Dict[str, Any]] = []
        for i in range(count):
            if regime_len <= 0:
                regime_type = rng.choice(["bull", "bear", "sideways"], p=[0.38, 0.32, 0.30])
                regime_len = int(rng.integers(35, 95))
                if regime_type == "bull":
                    drift = 0.0007 * scale_factor
                    vol = 0.0085 * scale_factor
                elif regime_type == "bear":
                    drift = -0.0007 * scale_factor
                    vol = 0.0115 * scale_factor
                else:
                    drift = 0.0
                    vol = 0.0055 * scale_factor
            regime_len -= 1

            open_p = price
            ret = float(rng.normal(drift, vol))
            close_p = max(1.0, open_p * math.exp(ret))
            wick_up = abs(float(rng.normal(0, vol * 0.6)))
            wick_dn = abs(float(rng.normal(0, vol * 0.6)))
            high_p = max(open_p, close_p) * (1.0 + wick_up)
            low_p = max(0.5, min(open_p, close_p) * (1.0 - wick_dn))
            volume = float(rng.lognormal(mean=6.0, sigma=0.5)) * (1.0 + abs(ret) * 40.0)
            quote_vol = volume * close_p
            num_trades = int(max(50, volume * rng.uniform(8, 25)))
            open_time = start_ms + i * step_ms
            close_time = open_time + step_ms - 1

            candles.append(
                {
                    "open_time": open_time,
                    "close_time": close_time,
                    "open": round(open_p, 4),
                    "high": round(high_p, 4),
                    "low": round(low_p, 4),
                    "close": round(close_p, 4),
                    "volume": round(volume, 4),
                    "quote_volume": round(quote_vol, 2),
                    "num_trades": num_trades,
                    "is_closed": 1,
                }
            )
            price = close_p
        return candles
