"""
CLI script to download real Binance 1-minute historical candles and train the
Multi-Horizon Hybrid Transformer-LSTM (5m / 15m / 30m) model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import DATABASE_PATH, SUPPORTED_SYMBOLS
from app.data.binance_client import BinanceDataClient
from app.database.sqlite_db import SQLiteDatabase
from app.prediction.multi_horizon_predictor import predict_multi_horizon
from app.training.train_multi_horizon import MultiHorizonTrainingConfig, train_multi_horizon_model


def main():
    parser = argparse.ArgumentParser(description="Train 1-minute Multi-Horizon (5m/15m/30m) Transformer-LSTM")
    parser.add_argument("--symbol", default="BTCUSDT", choices=SUPPORTED_SYMBOLS)
    parser.add_argument("--candles", type=int, default=2500, help="Number of 1m historical candles to fetch")
    parser.add_argument("--epochs", type=int, default=50, help="Max epochs (early stopping=8)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-walk-forward", action="store_true")
    args = parser.parse_args()

    db = SQLiteDatabase(DATABASE_PATH)
    binance = BinanceDataClient(db)

    print("=" * 72)
    print(f"  Multi-Horizon 1m Training: {args.symbol} ({args.candles} candles, max {args.epochs} epochs)")
    print("=" * 72)

    candles, source = binance.fetch_historical_klines(args.symbol, "1m", total_candles=args.candles)
    print(f"[Data] Synced {len(candles)} 1m candles (source={source})")

    df_1m = db.get_candles_df(args.symbol, "1m", closed_only=True)
    val_report = binance.validate_market_data(df_1m, timeframe="1m")
    print(f"[Validation] {val_report}")

    cfg = MultiHorizonTrainingConfig(
        symbol=args.symbol,
        seq_len=60,
        batch_size=args.batch_size,
        epochs=args.epochs,
        early_stopping_patience=8,
        run_walk_forward=not args.no_walk_forward,
    )
    meta = train_multi_horizon_model(df_1m, cfg)

    print("\n[Training Complete]")
    print(f"  Epochs trained : {meta['training']['epochs_trained']} / {meta['training']['epochs_configured']}")
    print(f"  Best Val Loss  : {meta['training']['best_val_loss']}")
    print(f"  Device         : {meta['training']['device']}")
    print(f"  Artifacts      : {meta['artifacts']['weights_path']}")
    print("\n[Out-of-Sample Test Metrics]")
    print(json.dumps(meta["metrics"]["test"], indent=2))
    if meta["metrics"].get("walk_forward"):
        print("\n[Walk-Forward Aggregate Metrics]")
        print(json.dumps(meta["metrics"]["walk_forward"]["aggregate"], indent=2))

    print("\n[Sample Live Inference Verification]")
    pred = predict_multi_horizon(symbol=args.symbol, db=db, binance=binance)
    summary = {k: v for k, v in pred.items() if k not in ("recent_1m_prices", "data_validation")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
