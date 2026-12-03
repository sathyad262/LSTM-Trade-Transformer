"""Binance real-time WebSocket stream manager with reconnection and frontend client broadcast."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Set

import websockets
from fastapi import WebSocket

from app.config import BINANCE_WS_BASE_URL, SUPPORTED_SYMBOLS
from app.database.sqlite_db import SQLiteDatabase

logger = logging.getLogger(__name__)


class MarketWebSocketManager:
    """Streams live Binance mini-ticker & kline updates and broadcasts to frontend subscribers."""

    def __init__(self, db: SQLiteDatabase):
        self.db = db
        self.clients: Set[WebSocket] = set()
        self.latest_prices: Dict[str, Dict[str, Any]] = {}
        self.connected_to_binance: bool = False
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        self._stop_event.clear()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._binance_stream_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def connect_client(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)
        # Immediately push current snapshot
        await ws.send_json(
            {
                "type": "snapshot",
                "connected_to_binance": self.connected_to_binance,
                "prices": self.latest_prices,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    def disconnect_client(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        if not self.clients:
            return
        dead: list[WebSocket] = []
        for client in list(self.clients):
            try:
                await client.send_json(message)
            except Exception:
                dead.append(client)
        for d in dead:
            self.clients.discard(d)

    async def _binance_stream_loop(self) -> None:
        streams = "/".join(
            [f"{s.lower()}@ticker" for s in SUPPORTED_SYMBOLS]
            + [f"{s.lower()}@kline_15m" for s in SUPPORTED_SYMBOLS]
        )
        ws_url = f"{BINANCE_WS_BASE_URL.replace('/ws', '')}/stream?streams={streams}"
        backoff = 2.0

        while not self._stop_event.is_set():
            try:
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20, open_timeout=10) as ws:
                    self.connected_to_binance = True
                    backoff = 2.0
                    logger.info("Connected to Binance combined WebSocket stream.")
                    async for raw_msg in ws:
                        if self._stop_event.is_set():
                            break
                        payload = json.loads(raw_msg)
                        stream = payload.get("stream", "")
                        data = payload.get("data", {})

                        if stream.endswith("@ticker"):
                            sym = data.get("s", "")
                            update = {
                                "symbol": sym,
                                "price": float(data.get("c", 0.0)),
                                "change_24h_pct": float(data.get("P", 0.0)),
                                "high_24h": float(data.get("h", 0.0)),
                                "low_24h": float(data.get("l", 0.0)),
                                "volume_24h": float(data.get("v", 0.0)),
                                "quote_volume_24h": float(data.get("q", 0.0)),
                                "event_time": int(data.get("E", 0)),
                                "data_source": "binance_ws",
                            }
                            self.latest_prices[sym] = update
                            await self.broadcast({"type": "ticker", "data": update})

                        elif "@kline_" in stream:
                            k = data.get("k", {})
                            sym = k.get("s", "")
                            tf = k.get("i", "15m")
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
                            if is_closed and sym:
                                self.db.upsert_candles(sym, tf, [candle], data_source="binance")
                            await self.broadcast(
                                {
                                    "type": "kline",
                                    "symbol": sym,
                                    "timeframe": tf,
                                    "is_closed": is_closed,
                                    "candle": candle,
                                }
                            )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.connected_to_binance = False
                logger.warning("Binance WebSocket disconnected (%s). Retrying in %.1fs...", exc, backoff)
                await self.broadcast(
                    {
                        "type": "status",
                        "connected_to_binance": False,
                        "message": "Reconnecting to Binance live stream",
                    }
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 1.8, 30.0)
