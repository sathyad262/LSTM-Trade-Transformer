"""
Bootstrap script for TradeFormer AI:
  1. Downloads real historical Binance OHLCV candles for BTCUSDT, ETHUSDT, SOLUSDT (1h & 1d)
  2. Trains baseline + hybrid models (LSTM, GRU, Transformer, Hybrid Transformer-LSTM, Hybrid Transformer-GRU)
     on BTCUSDT (1h) so the dashboard immediately displays real benchmarks, predictions, regimes & backtests!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import DATABASE_PATH, SUPPORTED_SYMBOLS
from app.data.binance_client import BinanceDataClient
from app.database.sqlite_db import SQLiteDatabase
from app.services.platform_service import PlatformService
from app.training.trainer import TrainingConfig


def main():
    parser = argparse.ArgumentParser(description="Download Binance data and train initial TradeFormer AI models")
    parser.add_argument("--symbol", default="BTCUSDT", choices=SUPPORTED_SYMBOLS)
    parser.add_argument("--timeframe", default="1h", choices=["15m", "1h", "4h", "1d"])
    parser.add_argument("--candles", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lstm", "gru", "transformer", "hybrid_lstm", "hybrid_gru"],
    )
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    db = SQLiteDatabase(DATABASE_PATH)
    binance = BinanceDataClient(db)
    service = PlatformService(db, binance)

    print("=" * 72)
    print("  TradeFormer AI — Historical Data Sync & Initial Model Training")
    print("=" * 72)

    for sym in SUPPORTED_SYMBOLS:
        for tf in ("1h", "1d"):
            candles, src = binance.fetch_historical_klines(sym, tf, total_candles=args.candles)
            print(f"  [Data] {sym} ({tf}): synced {len(candles)} candles (source={src})")

    if args.skip_train:
        print("\nSkipping model training (--skip-train).")
        return

    print(f"\nTraining {len(args.models)} models on {args.symbol} ({args.timeframe}) for up to {args.epochs} epochs...")
    for mkey in args.models:
        print(f"\n  -> Training {mkey}...")
        cfg = TrainingConfig(
            symbol=args.symbol,
            timeframe=args.timeframe,
            model_key=mkey,
            epochs=args.epochs,
            patience=6,
            batch_size=32,
            lookback=60,
            use_pacf_lookback=True,
            run_walk_forward=(mkey == "hybrid_lstm"),
        )
        status = service.start_training(cfg, blocking=True)
        print(f"     {status['message']}")

    print("\nBootstrap complete! Launch the dashboard with run.bat.")


if __name__ == "__main__":
    main()
