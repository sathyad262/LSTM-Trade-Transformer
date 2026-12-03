"""
Automated Historical Binance Vision Data Download (2017+) & Resumable Model Training Script.

Downloads real historical 1-minute spot kline archives from https://data.binance.vision/
for BTCUSDT, ETHUSDT, and BNBUSDT, resamples chronologically into 15m/1h/4h/1d Parquet
datasets, validates them, and trains verified atomic checkpoints registered in
models/registry/{ASSET}/{TIMEFRAME}/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import DATABASE_PATH, SUPPORTED_TIMEFRAMES, TRAINING_ASSETS
from app.data.binance_client import BinanceDataClient
from app.database.model_lab_db import ModelLabDatabase
from app.database.sqlite_db import SQLiteDatabase
from app.training.automated_orchestrator import ALL_MODEL_KEYS, AutomatedTrainingOrchestrator


def main():
    parser = argparse.ArgumentParser(description="Automated Binance Vision 2017+ Downloader & 72-Config Trainer")
    parser.add_argument("--symbols", nargs="+", default=TRAINING_ASSETS)
    parser.add_argument("--max-months", type=int, default=None, help="Limit recent monthly archives (None = full 2017+ history)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-candles", type=int, default=6000)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--all-72", action="store_true", help="Train all 72 configurations sequentially")
    parser.add_argument("--configs", nargs="+", default=None, help="Specific configs as SYMBOL:MODEL:TF (e.g. BTCUSDT:lstm:15m)")
    args = parser.parse_args()

    db = SQLiteDatabase(DATABASE_PATH)
    binance = BinanceDataClient(db)
    lab_db = ModelLabDatabase(db)
    orch = AutomatedTrainingOrchestrator(lab_db=lab_db, binance=binance)

    print("=" * 76)
    print("  LSTM Trade Transformer — Automated Historical Data & Checkpoint Pipeline")
    print("=" * 76)

    # 1. Discover actual earliest available dates on data.binance.vision
    print("\n[Phase 1] Discovering actual earliest available archives on data.binance.vision...")
    for sym in args.symbols:
        months = orch.downloader.discover_available_months(sym, interval="1m", start_year=2017)
        if months:
            print(f"  {sym}: {len(months)} monthly 1m archives available ({months[0][0]:04d}-{months[0][1]:02d} to {months[-1][0]:04d}-{months[-1][1]:02d})")
        else:
            print(f"  {sym}: could not discover remote months")

    if not args.skip_download:
        print("\n[Phase 2] Downloading historical 1m archives & resampling into 15m/1h/4h/1d Parquet...")
        dl_res = orch.start_historical_download(
            symbols=args.symbols, max_months=args.max_months, resume=True, blocking=True
        )
        for r in dl_res["results"]:
            print(
                f"  [{r['symbol']}] {r['earliest_month']} -> {r['latest_month']} | "
                f"downloaded={r['months_downloaded']}, resumed={r['months_resumed']}, "
                f"1m_candles={r['total_1m_candles']:,}"
            )
            for tf, info in r["resampled"].items():
                print(
                    f"      {tf:>3}: {info['total_candles']:>7,} candles | "
                    f"{info['earliest_date']} -> {info['latest_date']} | {info['size_mb']} MB | {info['validation_status']}"
                )

    # 2. Determine configurations to train
    if args.all_72:
        plan = [(s, m, tf) for s in TRAINING_ASSETS for tf in SUPPORTED_TIMEFRAMES for m in ALL_MODEL_KEYS]
    elif args.configs:
        plan = []
        for c in args.configs:
            sym, mk, tf = c.split(":")
            plan.append((sym.upper(), mk.lower(), tf.lower()))
    else:
        # Priority set: BTCUSDT 15m across all 6 architectures + BTCUSDT 1h/4h/1d LSTM + ETHUSDT & BNBUSDT 15m LSTM
        plan = [
            ("BTCUSDT", "lstm", "15m"),
            ("BTCUSDT", "gru", "15m"),
            ("BTCUSDT", "transformer", "15m"),
            ("BTCUSDT", "hybrid_lstm", "15m"),
            ("BTCUSDT", "hybrid_gru", "15m"),
            ("BTCUSDT", "hybrid_three_stream", "15m"),
            ("BTCUSDT", "lstm", "1h"),
            ("BTCUSDT", "lstm", "4h"),
            ("BTCUSDT", "lstm", "1d"),
            ("ETHUSDT", "lstm", "15m"),
            ("BNBUSDT", "lstm", "15m"),
        ]

    print(f"\n[Phase 3] Sequentially training {len(plan)} configuration(s) (epochs={args.epochs}, AdamW+Huber)...")
    completed, failed = [], []
    for idx, (sym, mk, tf) in enumerate(plan, start=1):
        try:
            ckpt = orch.train_single_configuration(
                symbol=sym,
                model_key=mk,
                timeframe=tf,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seq_len=60,
                max_candles=args.max_candles,
                exp_num=idx,
                total_exps=len(plan),
            )
            tm = ckpt["test_metrics"]
            hm = ckpt["horizon_metrics"].get("test", {})
            print(
                f"  [{idx:02d}/{len(plan):02d}] READY {ckpt['checkpoint_id']} | "
                f"MDA={tm.get('mda')}% | RMSE=${tm.get('rmse'):,.2f} | R2={tm.get('r2')} | "
                f"5m/15m/30m DA={hm.get('5m',{}).get('directional_accuracy')}%/"
                f"{hm.get('15m',{}).get('directional_accuracy')}%/"
                f"{hm.get('30m',{}).get('directional_accuracy')}% | "
                f"lat={ckpt['inference_latency_ms']}ms [{ckpt['device']}]"
            )
            completed.append(ckpt["checkpoint_id"])
        except Exception as exc:
            print(f"  [{idx:02d}/{len(plan):02d}] FAILED {sym}:{mk}:{tf} -> {exc}")
            failed.append(f"{sym}:{mk}:{tf}: {exc}")

    print("\n" + "=" * 76)
    print(f"  Summary: {len(completed)} READY, {len(failed)} FAILED")
    print("=" * 76)


if __name__ == "__main__":
    main()
