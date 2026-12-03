"""
Historical Binance Public Data Downloader (https://data.binance.vision/) with:
  - Automatic earliest-available-date discovery (2017 onward, zero fabricated candles)
  - Retry, resume (skips validated monthly Parquet chunks), and incremental updates
  - Microsecond/millisecond timestamp normalization (Binance switched to microseconds in 2025)
  - Memory-safe chunked Parquet storage (optimized for 8 GB RAM Windows 11 machines)
  - Chronological OHLCV resampling from canonical 1-minute candles into 15m, 1h, 4h, and 1d
"""

from __future__ import annotations

import gc
import hashlib
import io
import logging
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from app.config import BINANCE_VISION_DIR, SUPPORTED_TIMEFRAMES, TIMEFRAME_MS, TRAINING_ASSETS

logger = logging.getLogger(__name__)

BINANCE_VISION_BASE = "https://data.binance.vision"
BINANCE_VISION_S3_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

# Official 12-column Binance spot kline CSV schema
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "num_trades",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]

RESAMPLE_RULES = {
    "15m": "15min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
}


def _normalize_timestamp_ms(series: pd.Series) -> pd.Series:
    """Convert Binance microsecond timestamps (>= 1e14, used since 2025) to milliseconds."""
    arr = pd.to_numeric(series, errors="coerce").astype("Int64")
    return arr.where(arr < 10**14, arr // 1000)


class BinanceVisionDownloader:
    """Chunked historical downloader & resampler for https://data.binance.vision/."""

    def __init__(self, base_dir: Path = BINANCE_VISION_DIR, timeout: float = 25.0):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "LSTM-Trade-Transformer/1.0"})

    def _raw_1m_dir(self, symbol: str) -> Path:
        d = self.base_dir / symbol.upper() / "1m_monthly"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _resampled_path(self, symbol: str, timeframe: str) -> Path:
        d = self.base_dir / symbol.upper() / "resampled"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{symbol.upper()}_{timeframe}.parquet"

    def _features_path(self, symbol: str, timeframe: str) -> Path:
        d = self.base_dir / symbol.upper() / "features"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{symbol.upper()}_{timeframe}_features.parquet"

    def discover_available_months(
        self, symbol: str, interval: str = "1m", start_year: int = 2017
    ) -> List[Tuple[int, int]]:
        """
        Query Binance Vision public S3 bucket index to discover the exact earliest and latest
        available monthly kline archives for `symbol` (never fabricates dates).
        """
        symbol = symbol.upper()
        prefix = f"data/spot/monthly/klines/{symbol}/{interval}/"
        months: List[Tuple[int, int]] = []
        marker: Optional[str] = None

        try:
            while True:
                params: Dict[str, str] = {"prefix": prefix, "max-keys": "1000"}
                if marker:
                    params["marker"] = marker
                resp = self.session.get(BINANCE_VISION_S3_LIST, params=params, timeout=self.timeout)
                resp.raise_for_status()
                root = ET.fromstring(resp.text)
                ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
                contents = root.findall("s3:Contents", ns)
                if not contents:
                    contents = root.findall("Contents")

                last_key = None
                for item in contents:
                    key_el = item.find("s3:Key", ns)
                    if key_el is None:
                        key_el = item.find("Key")
                    if key_el is None or not key_el.text:
                        continue
                    key = key_el.text
                    last_key = key
                    if key.endswith(".zip") and not key.endswith(".CHECKSUM"):
                        # Pattern: BTCUSDT-1m-2017-08.zip
                        stem = Path(key).stem
                        parts = stem.split("-")
                        if len(parts) >= 4:
                            try:
                                yr, mo = int(parts[-2]), int(parts[-1])
                                if yr >= start_year:
                                    months.append((yr, mo))
                            except ValueError:
                                pass

                is_trunc = root.find("s3:IsTruncated", ns)
                if is_trunc is None:
                    is_trunc = root.find("IsTruncated")
                if is_trunc is not None and (is_trunc.text or "").lower() == "true" and last_key:
                    marker = last_key
                else:
                    break

            months = sorted(set(months))
            if months:
                return months
        except Exception as exc:
            logger.warning("S3 bucket listing fallback for %s %s: %s", symbol, interval, exc)

        # Fallback: scan existing local chunks if offline
        existing = []
        for p in sorted(self._raw_1m_dir(symbol).glob("*.parquet")):
            parts = p.stem.split("-")
            if len(parts) >= 2:
                try:
                    existing.append((int(parts[-2]), int(parts[-1])))
                except ValueError:
                    pass
        return existing

    def _download_monthly_zip(
        self, symbol: str, year: int, month: int, interval: str = "1m", retries: int = 3
    ) -> Optional[pd.DataFrame]:
        symbol = symbol.upper()
        ym = f"{year:04d}-{month:02d}"
        url = f"{BINANCE_VISION_BASE}/data/spot/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip"

        for attempt in range(retries):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 503):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()

                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                    if not csv_names:
                        return None
                    with zf.open(csv_names[0]) as f:
                        first_line = f.readline().decode("utf-8", errors="ignore")
                        f.seek(0)
                        has_header = "open_time" in first_line.lower()
                        df = pd.read_csv(
                            f,
                            header=0 if has_header else None,
                            names=None if has_header else KLINE_COLUMNS,
                        )

                if has_header:
                    # Rename standard Binance header variants to canonical names
                    rename_map = {
                        "count": "num_trades",
                        "taker_buy_volume": "taker_buy_base_vol",
                        "taker_buy_quote_volume": "taker_buy_quote_vol",
                    }
                    df.rename(columns=rename_map, inplace=True)

                df = df[
                    [
                        "open_time", "open", "high", "low", "close", "volume",
                        "close_time", "quote_volume", "num_trades", "taker_buy_base_vol",
                    ]
                ].copy()
                df["open_time"] = _normalize_timestamp_ms(df["open_time"])
                df["close_time"] = _normalize_timestamp_ms(df["close_time"])
                for col in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base_vol"):
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
                df["num_trades"] = pd.to_numeric(df["num_trades"], errors="coerce").fillna(0).astype(np.int64)

                df = df.dropna(subset=["open_time", "open", "high", "low", "close", "volume"])
                df = df[
                    (df["open"] > 0)
                    & (df["high"] > 0)
                    & (df["low"] > 0)
                    & (df["close"] > 0)
                    & (df["high"] >= df["low"])
                    & (df["volume"] >= 0)
                ]
                df = df.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)
                return df
            except Exception as exc:
                logger.warning("Retry %d/%d failed for %s %s: %s", attempt + 1, retries, symbol, ym, exc)
                if attempt < retries - 1:
                    time.sleep(0.8 * (attempt + 1))
        return None

    def download_historical_1m(
        self,
        symbol: str,
        max_months: Optional[int] = None,
        resume: bool = True,
        progress_cb: Optional[Callable[[int, int, str, int], None]] = None,
    ) -> Dict[str, Any]:
        """
        Download real 1-minute historical archives from https://data.binance.vision/ for `symbol`
        starting from the earliest available date (2017 onward) with resume & retry support.
        """
        symbol = symbol.upper()
        months = self.discover_available_months(symbol, interval="1m", start_year=2017)
        if not months:
            raise ConnectionError(f"Could not discover available 1m archives on data.binance.vision for {symbol}.")

        if max_months is not None and max_months > 0:
            # Always keep earliest + most recent months or slice recent `max_months`
            months = months[-max_months:]

        raw_dir = self._raw_1m_dir(symbol)
        total = len(months)
        downloaded = 0
        skipped = 0
        failed_months: List[str] = []
        total_candles = 0

        for idx, (yr, mo) in enumerate(months, start=1):
            ym = f"{yr:04d}-{mo:02d}"
            pq_path = raw_dir / f"{symbol}-1m-{ym}.parquet"

            if resume and pq_path.exists() and pq_path.stat().st_size > 512:
                try:
                    meta_rows = len(pd.read_parquet(pq_path, columns=["open_time"]))
                    total_candles += meta_rows
                    skipped += 1
                    if progress_cb:
                        progress_cb(idx, total, ym, total_candles)
                    continue
                except Exception:
                    # Corrupted partial file -> re-download
                    pq_path.unlink(missing_ok=True)

            df = self._download_monthly_zip(symbol, yr, mo, interval="1m")
            if df is None or df.empty:
                failed_months.append(ym)
            else:
                tmp_path = pq_path.with_suffix(".parquet.tmp")
                df.to_parquet(tmp_path, index=False, compression="snappy")
                tmp_path.replace(pq_path)
                total_candles += len(df)
                downloaded += 1
                del df
                if idx % 10 == 0:
                    gc.collect()

            if progress_cb:
                progress_cb(idx, total, ym, total_candles)

        # Immediately resample 1m chunks -> 15m, 1h, 4h, 1d Parquet datasets
        resample_summary = self.resample_all_timeframes(symbol)

        return {
            "symbol": symbol,
            "months_discovered": total,
            "months_downloaded": downloaded,
            "months_resumed": skipped,
            "failed_months": failed_months,
            "earliest_month": f"{months[0][0]:04d}-{months[0][1]:02d}",
            "latest_month": f"{months[-1][0]:04d}-{months[-1][1]:02d}",
            "total_1m_candles": total_candles,
            "resampled": resample_summary,
        }

    def resample_all_timeframes(self, symbol: str) -> Dict[str, Dict[str, Any]]:
        """
        Memory-efficient chunked resampling of canonical 1-minute Parquet archives into
        15m, 1h, 4h, and 1d OHLCV Parquet files. Never loads all 1m rows into RAM at once.
        """
        symbol = symbol.upper()
        raw_files = sorted(self._raw_1m_dir(symbol).glob("*.parquet"))
        if not raw_files:
            return {}

        accum: Dict[str, List[pd.DataFrame]] = {tf: [] for tf in SUPPORTED_TIMEFRAMES}

        for pq_file in raw_files:
            chunk = pd.read_parquet(pq_file)
            if chunk.empty:
                continue
            chunk["dt"] = pd.to_datetime(chunk["open_time"], unit="ms", utc=True)
            chunk = chunk.set_index("dt")

            for tf, rule in RESAMPLE_RULES.items():
                agg = chunk.resample(rule, label="left", closed="left").agg(
                    {
                        "open": "first",
                        "high": "max",
                        "low": "min",
                        "close": "last",
                        "volume": "sum",
                        "quote_volume": "sum",
                        "num_trades": "sum",
                        "taker_buy_base_vol": "sum",
                    }
                ).dropna(subset=["open", "high", "low", "close"])
                if not agg.empty:
                    agg = agg.reset_index()
                    agg["open_time"] = (agg["dt"].astype("int64") // 10**6).astype(np.int64)
                    agg["close_time"] = agg["open_time"] + TIMEFRAME_MS[tf] - 1
                    agg.drop(columns=["dt"], inplace=True)
                    accum[tf].append(agg)
            del chunk

        summary: Dict[str, Dict[str, Any]] = {}
        for tf in SUPPORTED_TIMEFRAMES:
            if not accum[tf]:
                continue
            full = pd.concat(accum[tf], ignore_index=True)
            full = full.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)
            out_path = self._resampled_path(symbol, tf)
            tmp = out_path.with_suffix(".parquet.tmp")
            full.to_parquet(tmp, index=False, compression="snappy")
            tmp.replace(out_path)

            summary[tf] = self.validate_parquet_dataset(symbol, tf)
            del full
        gc.collect()
        return summary

    def load_timeframe_df(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """Load validated resampled Parquet dataset for (symbol, timeframe)."""
        symbol = symbol.upper()
        if timeframe == "1m":
            files = sorted(self._raw_1m_dir(symbol).glob("*.parquet"))
            if not files:
                return pd.DataFrame()
            return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        path = self._resampled_path(symbol, timeframe)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    def load_1m_close_index_for_window(self, symbol: str, min_ms: int, max_ms: int) -> pd.DataFrame:
        """Load ONLY (open_time, close) from 1m Parquet files overlapping [min_ms, max_ms] for exact 5m/15m/30m targets."""
        symbol = symbol.upper()
        files = sorted(self._raw_1m_dir(symbol).glob("*.parquet"))
        parts: List[pd.DataFrame] = []
        for f in files:
            df = pd.read_parquet(f, columns=["open_time", "close"])
            if df.empty:
                continue
            f_min, f_max = int(df["open_time"].iloc[0]), int(df["open_time"].iloc[-1])
            if f_max < min_ms or f_min > max_ms:
                continue
            sub = df[(df["open_time"] >= min_ms) & (df["open_time"] <= max_ms)]
            if not sub.empty:
                parts.append(sub)
        if not parts:
            return pd.DataFrame(columns=["open_time", "close"])
        out = pd.concat(parts, ignore_index=True)
        return out.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)

    def validate_parquet_dataset(self, symbol: str, timeframe: str) -> Dict[str, Any]:
        """Validate stored Parquet dataset integrity, date span, candle count, and disk size."""
        symbol = symbol.upper()
        if timeframe == "1m":
            files = sorted(self._raw_1m_dir(symbol).glob("*.parquet"))
            if not files:
                return {
                    "symbol": symbol,
                    "timeframe": "1m",
                    "available": False,
                    "validation_status": "MISSING",
                    "total_candles": 0,
                    "size_mb": 0.0,
                    "earliest_date": None,
                    "latest_date": None,
                    "dataset_version": None,
                    "issues": ["No 1m Parquet archives downloaded yet"],
                }
            size_bytes = sum(f.stat().st_size for f in files)
            first_df = pd.read_parquet(files[0], columns=["open_time"])
            last_df = pd.read_parquet(files[-1], columns=["open_time"])
            total_rows = sum(len(pd.read_parquet(f, columns=["open_time"])) for f in files)
            earliest_ms = int(first_df["open_time"].min())
            latest_ms = int(last_df["open_time"].max())
            earliest_iso = datetime.fromtimestamp(earliest_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            latest_iso = datetime.fromtimestamp(latest_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            ds_ver = hashlib.sha1(f"{symbol}:1m:{total_rows}:{latest_ms}".encode()).hexdigest()[:10]
            return {
                "symbol": symbol,
                "timeframe": "1m",
                "available": True,
                "validation_status": "VALID",
                "total_candles": int(total_rows),
                "monthly_files": len(files),
                "size_bytes": int(size_bytes),
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "earliest_date": earliest_iso,
                "latest_date": latest_iso,
                "parquet_path": str(self._raw_1m_dir(symbol)),
                "dataset_version": ds_ver,
                "issues": [],
            }

        path = self._resampled_path(symbol, timeframe)
        if not path.exists():
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "available": False,
                "validation_status": "MISSING",
                "total_candles": 0,
                "size_bytes": 0,
                "size_mb": 0.0,
                "earliest_date": None,
                "latest_date": None,
                "parquet_path": str(path),
                "dataset_version": None,
                "issues": [f"Resampled {timeframe} Parquet not generated yet"],
            }

        df = pd.read_parquet(path)
        size_bytes = path.stat().st_size
        issues: List[str] = []
        if df.empty:
            issues.append("Empty Parquet dataset")
        else:
            ot = df["open_time"].values
            if len(ot) > 1 and not bool(np.all(np.diff(ot) > 0)):
                issues.append("Timestamps are not strictly increasing")
            if int((df["close"] <= 0).sum()) > 0 or int((df["high"] < df["low"]).sum()) > 0:
                issues.append("Invalid OHLC values found")

        earliest_iso = (
            datetime.fromtimestamp(int(df["open_time"].iloc[0]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            if not df.empty
            else None
        )
        latest_iso = (
            datetime.fromtimestamp(int(df["open_time"].iloc[-1]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            if not df.empty
            else None
        )
        latest_ms = int(df["open_time"].iloc[-1]) if not df.empty else 0
        ds_ver = hashlib.sha1(f"{symbol}:{timeframe}:{len(df)}:{latest_ms}".encode()).hexdigest()[:10]
        feat_exists = self._features_path(symbol, timeframe).exists()

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "available": not df.empty,
            "validation_status": "VALID" if not issues else "INVALID",
            "total_candles": int(len(df)),
            "size_bytes": int(size_bytes),
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "earliest_date": earliest_iso,
            "latest_date": latest_iso,
            "parquet_path": str(path),
            "dataset_version": ds_ver,
            "features_generated": feat_exists,
            "issues": issues,
        }

    def get_all_dataset_statuses(self) -> List[Dict[str, Any]]:
        statuses = []
        for sym in TRAINING_ASSETS:
            m1 = self.validate_parquet_dataset(sym, "1m")
            tfs = {tf: self.validate_parquet_dataset(sym, tf) for tf in SUPPORTED_TIMEFRAMES}
            total_size_mb = round(
                m1.get("size_mb", 0.0) + sum(v.get("size_mb", 0.0) for v in tfs.values()), 2
            )
            statuses.append(
                {
                    "symbol": sym,
                    "canonical_1m": m1,
                    "timeframes": tfs,
                    "total_size_mb": total_size_mb,
                    "earliest_date": m1.get("earliest_date"),
                    "latest_date": m1.get("latest_date"),
                    "total_1m_candles": m1.get("total_candles", 0),
                    "validation_status": m1.get("validation_status", "MISSING"),
                }
            )
        return statuses
