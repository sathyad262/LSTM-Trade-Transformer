"""
Central Automated 72-Configuration Resumable Training Orchestrator.

Supports all 6 architectures × 3 assets (BTCUSDT, ETHUSDT, BNBUSDT) × 4 timeframes (15m, 1h, 4h, 1d) = 72 configurations.
Features:
  - Zero-copy PyTorch SlidingWindowDataset (keeps RAM < 100 MB even on 2017–present 15m datasets)
  - AdamW optimizer + Huber multi-horizon & multi-task loss + early stopping
  - Chronological 70% train / 15% validation / 15% blind test splits
  - Automatic CUDA detection with explicit CPU fallback (never claims CUDA on CPU)
  - Adaptive batch size (16 or 32) + gc.collect() / torch.cuda.empty_cache() cleanup
  - Pause, Resume, Cancel, and Restart Recovery persisted in SQLite
  - Exact 9-state status lifecycle:
      NOT TRAINED | QUEUED | DOWNLOADING | PREPROCESSING | TRAINING |
      VALIDATING | CHECKPOINT SAVED | READY FOR PREDICTION | FAILED
"""

from __future__ import annotations

import copy
import gc
import logging
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset

from app.config import RANDOM_SEED, SUPPORTED_TIMEFRAMES, TRAINING_ASSETS, get_device
from app.data.binance_client import BinanceDataClient
from app.data.binance_vision_downloader import BinanceVisionDownloader
from app.database.model_lab_db import ModelLabDatabase
from app.features.automated_features import (
    AUTOMATED_FEATURE_COLUMNS,
    AutomatedScalerBundle,
    attach_multi_horizon_and_task_targets,
    compute_automated_features,
)
from app.models.checkpoint_registry import (
    AutomatedMultiHorizonModel,
    CheckpointRegistry,
)
from app.models.factory import MODEL_CATALOG
from app.training.trainer import get_hardware_telemetry, set_reproducible_seed

logger = logging.getLogger(__name__)

ALL_MODEL_KEYS = ["lstm", "gru", "transformer", "hybrid_lstm", "hybrid_gru", "hybrid_three_stream"]


class ZeroCopySequenceDataset(Dataset):
    """Memory-efficient sliding window dataset slicing on demand (avoids 3D tensor RAM explosion)."""

    def __init__(
        self,
        X_scaled: np.ndarray,
        y_next: np.ndarray,
        y_horizons: np.ndarray,
        y_regime: np.ndarray,
        y_vol_cls: np.ndarray,
        y_vol_cont: np.ndarray,
        y_risk: np.ndarray,
        seq_len: int,
        start_idx: int,
        end_idx: int,
    ):
        self.X = X_scaled
        self.y_next = y_next
        self.y_horizons = y_horizons
        self.y_regime = y_regime
        self.y_vol_cls = y_vol_cls
        self.y_vol_cont = y_vol_cont
        self.y_risk = y_risk
        self.seq_len = seq_len
        self.indices = np.arange(max(start_idx, seq_len - 1), end_idx, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int):
        t = int(self.indices[idx])
        seq = self.X[t - self.seq_len + 1 : t + 1]
        return (
            torch.from_numpy(seq.copy()),
            torch.tensor(self.y_next[t], dtype=torch.float32),
            torch.from_numpy(self.y_horizons[t].copy()),
            torch.tensor(self.y_regime[t], dtype=torch.long),
            torch.tensor(self.y_vol_cls[t], dtype=torch.long),
            torch.tensor(self.y_vol_cont[t], dtype=torch.float32),
            torch.tensor(self.y_risk[t], dtype=torch.float32),
        )


def _adaptive_batch_size(requested: int) -> int:
    vm = psutil.virtual_memory()
    if vm.available / (1024 ** 3) < 2.0:
        return min(requested, 16)
    return 16 if requested <= 16 else 32


class AutomatedTrainingOrchestrator:
    """Sequential, resumable orchestrator for historical data & 72-configuration training."""

    def __init__(
        self,
        lab_db: ModelLabDatabase,
        binance: BinanceDataClient,
        downloader: Optional[BinanceVisionDownloader] = None,
        registry: Optional[CheckpointRegistry] = None,
    ):
        self.lab_db = lab_db
        self.binance = binance
        self.downloader = downloader or BinanceVisionDownloader()
        self.registry = registry or CheckpointRegistry()

        # Recover any interrupted items left running prior to an app restart
        self.lab_db.recover_interrupted_queue_items()

        self._lock = threading.RLock()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = running, cleared = paused
        self._cancel_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._dl_worker: Optional[threading.Thread] = None

        self._state: Dict[str, Any] = {
            "running": False,
            "paused": False,
            "cancelled": False,
            "status": "IDLE",
            "current_symbol": None,
            "current_model_key": None,
            "current_model_name": None,
            "current_timeframe": None,
            "experiment_number": 0,
            "total_experiments": 0,
            "epoch": 0,
            "total_epochs": 0,
            "train_loss": None,
            "val_loss": None,
            "best_val_loss": None,
            "duration_seconds": 0.0,
            "history": [],
            "message": "Automated Training Center ready",
            "error": None,
            "hardware": get_hardware_telemetry(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        self._dl_state: Dict[str, Any] = {
            "active": False,
            "symbol": None,
            "status": "IDLE",
            "months_done": 0,
            "months_total": 0,
            "progress_pct": 0.0,
            "current_month": None,
            "candles_downloaded": 0,
            "message": "Historical Data Center ready",
            "error": None,
        }

    def _update_state(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)
            self._state["hardware"] = get_hardware_telemetry()
            self._state["updated_at"] = datetime.now(timezone.utc).isoformat()

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            snap = copy.deepcopy(self._state)
            snap["hardware"] = get_hardware_telemetry()
            return snap

    def get_download_state(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._dl_state)

    # ------------------------------------------------------------------
    # Historical Data Center Operations
    # ------------------------------------------------------------------
    def sync_datasets_metadata(self) -> List[Dict[str, Any]]:
        statuses = self.downloader.get_all_dataset_statuses()
        for item in statuses:
            self.lab_db.upsert_dataset_record(item["canonical_1m"])
            for tf_info in item["timeframes"].values():
                self.lab_db.upsert_dataset_record(tf_info)
        return statuses

    def start_historical_download(
        self,
        symbols: Optional[List[str]] = None,
        max_months: Optional[int] = None,
        resume: bool = True,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        target_syms = [s.upper() for s in (symbols or TRAINING_ASSETS)]
        with self._lock:
            if self._dl_state["active"]:
                raise RuntimeError("A historical dataset download is already in progress.")
            self._dl_state.update(
                active=True,
                symbol=target_syms[0],
                status="DOWNLOADING",
                months_done=0,
                months_total=0,
                progress_pct=0.0,
                current_month=None,
                candles_downloaded=0,
                message=f"Starting Binance Vision download for {', '.join(target_syms)}...",
                error=None,
            )

        def _worker():
            results = []
            try:
                for sym in target_syms:
                    job_id = self.lab_db.create_download_job(sym)

                    def on_prog(done: int, total: int, ym: str, candles: int) -> None:
                        pct = round((done / max(1, total)) * 100.0, 1)
                        self.lab_db.update_download_job(job_id, "DOWNLOADING", total, done, candles, ym)
                        with self._lock:
                            self._dl_state.update(
                                symbol=sym,
                                status="DOWNLOADING",
                                months_done=done,
                                months_total=total,
                                progress_pct=pct,
                                current_month=ym,
                                candles_downloaded=candles,
                                message=f"[{sym}] Syncing {ym} ({done}/{total} months, {candles:,} 1m candles)...",
                            )

                    res = self.downloader.download_historical_1m(
                        sym, max_months=max_months, resume=resume, progress_cb=on_prog
                    )
                    self.lab_db.update_download_job(
                        job_id,
                        "COMPLETED",
                        res["months_discovered"],
                        res["months_discovered"],
                        res["total_1m_candles"],
                        res["latest_month"],
                        completed=True,
                    )
                    results.append(res)

                self.sync_datasets_metadata()
                with self._lock:
                    self._dl_state.update(
                        active=False,
                        status="COMPLETED",
                        progress_pct=100.0,
                        message=f"Historical download & resampling complete for {', '.join(target_syms)}.",
                    )
                return results
            except Exception as exc:
                logger.exception("Historical data download failed")
                with self._lock:
                    self._dl_state.update(
                        active=False,
                        status="FAILED",
                        error=str(exc),
                        message=f"Download failed: {exc}",
                    )
                raise

        if blocking:
            return {"completed": True, "results": _worker()}

        self._dl_worker = threading.Thread(target=_worker, daemon=True)
        self._dl_worker.start()
        return {"started": True, "download_state": self.get_download_state()}

    def generate_features_for_datasets(self, symbols: Optional[List[str]] = None) -> Dict[str, Any]:
        target_syms = [s.upper() for s in (symbols or TRAINING_ASSETS)]
        generated = []
        for sym in target_syms:
            for tf in SUPPORTED_TIMEFRAMES:
                df = self.downloader.load_timeframe_df(sym, tf)
                if df.empty or len(df) < 250:
                    continue
                feat_df = compute_automated_features(df)
                out_path = self.downloader._features_path(sym, tf)
                tmp = out_path.with_suffix(".parquet.tmp")
                feat_df.to_parquet(tmp, index=False, compression="snappy")
                tmp.replace(out_path)
                generated.append({"symbol": sym, "timeframe": tf, "rows": int(len(feat_df)), "features": len(AUTOMATED_FEATURE_COLUMNS)})
                del df, feat_df
                gc.collect()
        self.sync_datasets_metadata()
        return {"generated": generated}

    # ------------------------------------------------------------------
    # Single Configuration Training + Verification + Registration
    # ------------------------------------------------------------------
    def _evaluate_split(
        self,
        model: AutomatedMultiHorizonModel,
        ds: ZeroCopySequenceDataset,
        scaler: AutomatedScalerBundle,
        prices: np.ndarray,
        device: torch.device,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if len(ds) == 0:
            return {}, {}
        model.eval()
        loader = DataLoader(ds, batch_size=64, shuffle=False)

        p_next_list, p_hor_list, p_reg_list = [], [], []
        y_next_list, y_hor_list, y_reg_list = [], [], []

        with torch.inference_mode():
            for xb, yn, yh, yreg, *_ in loader:
                out = model(xb.to(device))
                p_next_list.append(out["price_return"].cpu().numpy())
                p_hor_list.append(out["horizon_returns"].cpu().numpy())
                p_reg_list.append(out["regime_logits"].cpu().numpy())
                y_next_list.append(yn.numpy())
                y_hor_list.append(yh.numpy())
                y_reg_list.append(yreg.numpy())

        pred_next_lr = np.clip(scaler.inverse_next_return(np.concatenate(p_next_list)), -0.25, 0.25)
        actual_next_lr = scaler.inverse_next_return(np.concatenate(y_next_list))
        p_ref = prices[ds.indices]

        pred_price = p_ref * np.exp(pred_next_lr)
        actual_price = p_ref * np.exp(actual_next_lr)

        mae = float(mean_absolute_error(actual_price, pred_price))
        rmse = float(np.sqrt(mean_squared_error(actual_price, pred_price)))
        mape = float(np.mean(np.abs((actual_price - pred_price) / np.where(actual_price == 0, 1e-8, actual_price))) * 100.0)
        r2 = float(r2_score(actual_price, pred_price)) if len(actual_price) > 2 else 0.0
        nz = actual_next_lr != 0
        mda = float(np.mean(np.sign(pred_next_lr[nz]) == np.sign(actual_next_lr[nz])) * 100.0) if np.any(nz) else 50.0

        reg_logits = np.concatenate(p_reg_list)
        pred_reg = np.argmax(reg_logits, axis=-1)
        actual_reg = np.concatenate(y_reg_list)
        acc = float(accuracy_score(actual_reg, pred_reg) * 100.0)
        prec = float(precision_score(actual_reg, pred_reg, average="macro", zero_division=0) * 100.0)
        rec = float(recall_score(actual_reg, pred_reg, average="macro", zero_division=0) * 100.0)
        f1 = float(f1_score(actual_reg, pred_reg, average="macro", zero_division=0) * 100.0)

        overall = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 4),
            "r2": round(r2, 5),
            "mda": round(mda, 2),
            "regime_accuracy": round(acc, 2),
            "precision": round(prec, 2),
            "recall": round(rec, 2),
            "f1_score": round(f1, 2),
            "n_samples": int(len(actual_price)),
        }

        # Separate 5m / 15m / 30m horizon evaluation
        pred_hor_lr = np.clip(scaler.inverse_horizons(np.concatenate(p_hor_list, axis=0)), -0.20, 0.20)
        actual_hor_lr = scaler.inverse_horizons(np.concatenate(y_hor_list, axis=0))
        horizons: Dict[str, Dict[str, float]] = {}
        for idx, h_key in enumerate(("5m", "15m", "30m")):
            hp = p_ref * np.exp(pred_hor_lr[:, idx])
            ha = p_ref * np.exp(actual_hor_lr[:, idx])
            hnz = actual_hor_lr[:, idx] != 0
            hda = float(np.mean(np.sign(pred_hor_lr[hnz, idx]) == np.sign(actual_hor_lr[hnz, idx])) * 100.0) if np.any(hnz) else 50.0
            horizons[h_key] = {
                "mae": round(float(mean_absolute_error(ha, hp)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(ha, hp))), 4),
                "directional_accuracy": round(hda, 2),
                "n_samples": int(len(ha)),
            }

        return overall, horizons

    def train_single_configuration(
        self,
        symbol: str,
        model_key: str,
        timeframe: str,
        epochs: int = 25,
        batch_size: int = 32,
        seq_len: int = 60,
        max_candles: int = 12000,
        queue_item_id: Optional[int] = None,
        exp_num: int = 1,
        total_exps: int = 1,
        raw_df_override: Optional[pd.DataFrame] = None,
        df_1m_override: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Full 15-step training workflow for one (symbol, model_key, timeframe) configuration."""
        symbol = symbol.upper()
        model_key = model_key.lower()
        timeframe = timeframe.lower()
        set_reproducible_seed(RANDOM_SEED)
        t0 = time.time()

        def set_status(st: str, msg: str) -> None:
            if queue_item_id is not None:
                self.lab_db.update_queue_item(queue_item_id, st)
            self._update_state(
                status=st,
                current_symbol=symbol,
                current_model_key=model_key,
                current_model_name=MODEL_CATALOG[model_key]["name"],
                current_timeframe=timeframe,
                experiment_number=exp_num,
                total_experiments=total_exps,
                message=msg,
            )

        # Step 1-3: Dataset availability, download if missing, validate
        set_status("DOWNLOADING", f"[{exp_num}/{total_exps}] Checking historical dataset for {symbol} ({timeframe})...")
        dataset_version = "custom"
        if raw_df_override is not None:
            df_tf = raw_df_override.copy()
            df_1m_closes = df_1m_override
        else:
            df_tf = self.downloader.load_timeframe_df(symbol, timeframe)
            if df_tf.empty or len(df_tf) < 400:
                # Try Binance REST fallback / sync into SQLite so training works even before full Vision archive download
                df_tf, _ = self.binance.ensure_candles(symbol, timeframe, min_candles=1000, refresh_if_stale=False)
                dataset_version = f"rest_{len(df_tf)}"
                df_1m_closes = None
            else:
                val_info = self.downloader.validate_parquet_dataset(symbol, timeframe)
                if val_info["validation_status"] != "VALID":
                    raise ValueError(f"Dataset validation failed for {symbol} ({timeframe}): {val_info['issues']}")
                dataset_version = str(val_info["dataset_version"])
                # Cap most recent `max_candles` for fast CPU training on 8 GB RAM while retaining multi-year coverage
                if len(df_tf) > max_candles:
                    df_tf = df_tf.tail(max_candles).reset_index(drop=True)
                min_ms = int(df_tf["open_time"].iloc[0])
                max_ms = int(df_tf["open_time"].iloc[-1]) + 3_600_000
                df_1m_closes = self.downloader.load_1m_close_index_for_window(symbol, min_ms, max_ms)

        # Step 4-6: Feature engineering, multi-horizon targets, chronological 70/15/15 splits
        set_status("PREPROCESSING", f"[{exp_num}/{total_exps}] Computing 35 features & 5m/15m/30m targets ({symbol} {timeframe})...")
        feat_df = compute_automated_features(df_tf)
        if len(feat_df) < seq_len + 120:
            raise ValueError(f"Insufficient valid candles ({len(feat_df)}) for {symbol} ({timeframe}); need >= {seq_len + 120}.")

        prelim_train_end = int(len(feat_df) * 0.70)
        target_df, _ = attach_multi_horizon_and_task_targets(feat_df, df_1m_closes, train_end_idx=prelim_train_end)
        n = len(target_df)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        start_date = datetime.fromtimestamp(int(target_df["open_time"].iloc[0]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        end_date = datetime.fromtimestamp(int(target_df["open_time"].iloc[-1]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

        X_all = target_df[AUTOMATED_FEATURE_COLUMNS].values.astype(np.float64)
        y_next_all = target_df["target_next_log_return"].values.astype(np.float64)
        y_hor_all = target_df[["target_r_5", "target_r_15", "target_r_30"]].values.astype(np.float64)

        # Fit scalers EXCLUSIVELY on 70% training split
        scaler_bundle = AutomatedScalerBundle(AUTOMATED_FEATURE_COLUMNS)
        scaler_bundle.fit(X_all[:train_end], y_next_all[:train_end], y_hor_all[:train_end])

        X_sc = scaler_bundle.transform_X(X_all)
        y_next_sc = scaler_bundle.transform_next_return(y_next_all)
        y_hor_sc = scaler_bundle.transform_horizons(y_hor_all)
        y_reg = target_df["target_regime"].values.astype(np.int64)
        y_vc = target_df["target_vol_class"].values.astype(np.int64)
        y_vcont = target_df["target_vol_cont"].values.astype(np.float32)
        y_risk = target_df["target_risk_01"].values.astype(np.float32)
        prices = target_df["close"].values.astype(np.float64)

        train_ds = ZeroCopySequenceDataset(X_sc, y_next_sc, y_hor_sc, y_reg, y_vc, y_vcont, y_risk, seq_len, 0, train_end)
        val_ds = ZeroCopySequenceDataset(X_sc, y_next_sc, y_hor_sc, y_reg, y_vc, y_vcont, y_risk, seq_len, train_end, val_end)
        test_ds = ZeroCopySequenceDataset(X_sc, y_next_sc, y_hor_sc, y_reg, y_vc, y_vcont, y_risk, seq_len, val_end, n)

        # Step 7-10: Initialize architecture, detect CUDA, train with AdamW + Huber + Early Stopping
        device = get_device()
        eff_batch = _adaptive_batch_size(batch_size)
        model_cfg = {"d_model": 32, "num_heads": 4, "hidden_size": 16, "dropout": 0.2}

        set_status("TRAINING", f"[{exp_num}/{total_exps}] Training {MODEL_CATALOG[model_key]['name']} on {symbol} ({timeframe}) [{device}]...")

        huber = nn.HuberLoss(delta=1.0)
        ce = nn.CrossEntropyLoss()
        smooth_l1 = nn.SmoothL1Loss()

        best_val_loss = float("inf")
        history: List[Dict[str, float]] = []
        trained_model: Optional[AutomatedMultiHorizonModel] = None

        for _attempt in range(3):
            try:
                model = AutomatedMultiHorizonModel(
                    model_key=model_key,
                    input_dim=len(AUTOMATED_FEATURE_COLUMNS),
                    **model_cfg,
                ).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

                train_loader = DataLoader(train_ds, batch_size=eff_batch, shuffle=True)
                val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

                best_val_loss = float("inf")
                best_wts = copy.deepcopy(model.state_dict())
                wait = 0
                patience = 7
                history = []

                for ep in range(1, epochs + 1):
                    # Support Pause / Cancel cleanly between epochs
                    self._pause_event.wait()
                    if self._cancel_event.is_set():
                        raise InterruptedError("Training cancelled by user")

                    model.train()
                    tr_losses = []
                    for xb, yn, yh, yreg, yvc, yvcont, yrisk in train_loader:
                        xb = xb.to(device)
                        yn = yn.to(device)
                        yh = yh.to(device)
                        yreg = yreg.to(device)
                        yvc = yvc.to(device)
                        yvcont = yvcont.to(device)
                        yrisk = yrisk.to(device)

                        optimizer.zero_grad(set_to_none=True)
                        out = model(xb)
                        l_next = huber(out["price_return"], yn)
                        l_hor = (
                            huber(out["horizon_returns"][:, 0], yh[:, 0])
                            + huber(out["horizon_returns"][:, 1], yh[:, 1])
                            + huber(out["horizon_returns"][:, 2], yh[:, 2])
                        ) / 3.0
                        l_reg = ce(out["regime_logits"], yreg)
                        l_vol = ce(out["vol_logits"], yvc) + 5.0 * huber(out["vol_cont"], yvcont)
                        l_risk = smooth_l1(out["risk_score"], yrisk)
                        loss = l_next + 1.0 * l_hor + 0.4 * l_reg + 0.25 * l_vol + 0.2 * l_risk
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        tr_losses.append(float(loss.item()))

                    tr_loss = float(np.mean(tr_losses)) if tr_losses else 0.0

                    model.eval()
                    va_losses = []
                    with torch.inference_mode():
                        for xb, yn, yh, yreg, yvc, yvcont, yrisk in val_loader:
                            xb = xb.to(device)
                            out = model(xb)
                            l_next = huber(out["price_return"], yn.to(device))
                            l_hor = (
                                huber(out["horizon_returns"][:, 0], yh[:, 0].to(device))
                                + huber(out["horizon_returns"][:, 1], yh[:, 1].to(device))
                                + huber(out["horizon_returns"][:, 2], yh[:, 2].to(device))
                            ) / 3.0
                            l_reg = ce(out["regime_logits"], yreg.to(device))
                            l_vol = ce(out["vol_logits"], yvc.to(device)) + 5.0 * huber(out["vol_cont"], yvcont.to(device))
                            l_risk = smooth_l1(out["risk_score"], yrisk.to(device))
                            va_losses.append(float((l_next + l_hor + 0.4 * l_reg + 0.25 * l_vol + 0.2 * l_risk).item()))

                    va_loss = float(np.mean(va_losses)) if va_losses else tr_loss
                    scheduler.step(va_loss)

                    if va_loss < best_val_loss:
                        best_val_loss = va_loss
                        best_wts = copy.deepcopy(model.state_dict())
                        wait = 0
                    else:
                        wait += 1

                    history.append({"epoch": ep, "train_loss": round(tr_loss, 5), "val_loss": round(va_loss, 5)})
                    self._update_state(
                        epoch=ep,
                        total_epochs=epochs,
                        train_loss=round(tr_loss, 5),
                        val_loss=round(va_loss, 5),
                        best_val_loss=round(best_val_loss, 5),
                        duration_seconds=round(time.time() - t0, 1),
                        history=list(history),
                        message=f"[{exp_num}/{total_exps}] {symbol} {model_key} ({timeframe}) ep {ep}/{epochs} | tr={tr_loss:.4f} | va={va_loss:.4f}",
                    )
                    if wait >= patience:
                        break

                model.load_state_dict(best_wts)
                trained_model = model
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device.type == "cuda":
                    torch.cuda.empty_cache()
                    if eff_batch > 16:
                        eff_batch = 16
                    else:
                        device = torch.device("cpu")
                    continue
                raise

        if trained_model is None:
            raise RuntimeError("Training failed to produce a valid model.")

        # Step 11-12: Evaluate on untouched validation & blind test data
        set_status("VALIDATING", f"[{exp_num}/{total_exps}] Evaluating untouched test split & verifying checkpoint...")
        val_metrics, val_horizons = self._evaluate_split(trained_model, val_ds, scaler_bundle, prices, device)
        test_metrics, test_horizons = self._evaluate_split(trained_model, test_ds, scaler_bundle, prices, device)
        elapsed = round(time.time() - t0, 2)

        # Step 13: Atomic Checkpoint Save & Integrity Verification
        set_status("CHECKPOINT SAVED", f"[{exp_num}/{total_exps}] Saving atomic checkpoint & verifying SHA-256...")
        meta = self.registry.save_checkpoint_atomic(
            model=trained_model,
            scaler_bundle=scaler_bundle,
            symbol=symbol,
            model_key=model_key,
            timeframe=timeframe,
            model_config=model_cfg,
            seq_len=seq_len,
            dataset_version=dataset_version,
            training_date_start=start_date,
            training_date_end=end_date,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            horizon_metrics={"validation": val_horizons, "test": test_horizons},
            device_used=str(device),
            training_seconds=elapsed,
        )

        ckpt_record = self.lab_db.register_verified_checkpoint(meta, activate=True)

        # Also log into model_lab_experiments & metrics for unified Model Lab visibility
        exp_id = self.lab_db.create_experiment(
            experiment_name=f"Auto: {meta['checkpoint_id']}",
            experiment_type="automated",
            model_key=model_key,
            model_name=MODEL_CATALOG[model_key]["name"],
            symbol=symbol,
            timeframe=timeframe,
            device=str(device),
            lookback=seq_len,
            lookback_mode="fixed_60",
            epochs_configured=epochs,
            hyperparameters={**model_cfg, "optimizer": "AdamW", "loss": "Huber+MultiHorizon", "batch_size": eff_batch},
        )
        for row in history:
            self.lab_db.append_training_log(exp_id, row["epoch"], row["train_loss"], row["val_loss"], 0.001)
        self.lab_db.complete_experiment(
            experiment_id=exp_id,
            status="completed",
            lookback=seq_len,
            lookback_mode="fixed_60",
            epochs_trained=len(history),
            best_val_loss=best_val_loss,
            training_seconds=elapsed,
            selected_features=AUTOMATED_FEATURE_COLUMNS,
            checkpoint_path=meta["checkpoint_dir"],
        )
        self.lab_db.save_experiment_metrics(exp_id, "val", val_metrics)
        self.lab_db.save_experiment_metrics(exp_id, "test", test_metrics)

        if queue_item_id is not None:
            self.lab_db.update_queue_item(
                queue_item_id,
                "READY FOR PREDICTION",
                checkpoint_id=meta["checkpoint_id"],
                best_val_loss=round(best_val_loss, 5),
                training_seconds=elapsed,
            )

        # Step 14: Explicit resource cleanup
        del trained_model, train_ds, val_ds, test_ds, X_all, X_sc, target_df, feat_df
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return ckpt_record

    # ------------------------------------------------------------------
    # 72-Config Batch Queue Control (Start / Pause / Resume / Cancel)
    # ------------------------------------------------------------------
    def enqueue_and_start(
        self,
        symbols: List[str],
        model_keys: List[str],
        timeframes: List[str],
        epochs: int = 25,
        batch_size: int = 32,
        seq_len: int = 60,
        skip_already_ready: bool = False,
    ) -> Dict[str, Any]:
        configs = []
        for sym in symbols:
            for tf in timeframes:
                for mk in model_keys:
                    if skip_already_ready and self.lab_db.get_active_checkpoint(sym, mk, tf) is not None:
                        continue
                    configs.append({"symbol": sym, "model_key": mk, "timeframe": tf})

        if not configs:
            return {"started": False, "queued_count": 0, "message": "All selected configurations already have verified checkpoints."}

        batch_id = f"batch_{uuid.uuid4().hex[:8]}"
        self.lab_db.enqueue_training_batch(batch_id, configs, epochs=epochs, batch_size=batch_size, seq_len=seq_len)
        self._start_queue_worker_if_idle()
        return {"started": True, "batch_id": batch_id, "queued_count": len(configs), "state": self.get_state()}

    def _start_queue_worker_if_idle(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._cancel_event.clear()
            self._pause_event.set()
            self._worker = threading.Thread(target=self._queue_loop, daemon=True)
            self._worker.start()

    def _queue_loop(self) -> None:
        all_pending = [q for q in self.lab_db.list_queue_items(limit=500) if q["status"] == "QUEUED"]
        total = max(1, len(all_pending))
        done = 0

        self._update_state(running=True, paused=False, cancelled=False, total_experiments=total, error=None)

        while not self._cancel_event.is_set():
            self._pause_event.wait()
            if self._cancel_event.is_set():
                break

            item = self.lab_db.get_next_queued_item()
            if item is None:
                break

            done += 1
            try:
                ckpt = self.train_single_configuration(
                    symbol=item["symbol"],
                    model_key=item["model_key"],
                    timeframe=item["timeframe"],
                    epochs=item["epochs"],
                    batch_size=item["batch_size"],
                    seq_len=item["seq_len"],
                    queue_item_id=item["id"],
                    exp_num=done,
                    total_exps=total,
                )
                self._update_state(
                    status="READY FOR PREDICTION",
                    message=f"Saved & verified {ckpt['checkpoint_id']} (Test MDA: {ckpt['test_metrics'].get('mda', 0)}%)",
                )
            except InterruptedError:
                self.lab_db.update_queue_item(item["id"], "FAILED", error_message="Cancelled by user")
                break
            except Exception as exc:
                logger.exception("Queue item %s failed", item["id"])
                self.lab_db.update_queue_item(item["id"], "FAILED", error_message=str(exc))
                self._update_state(status="FAILED", error=str(exc), message=f"Failed {item['symbol']} {item['model_key']} ({item['timeframe']}): {exc}")

        self._update_state(
            running=False,
            paused=False,
            cancelled=self._cancel_event.is_set(),
            status="IDLE" if not self._cancel_event.is_set() else "CANCELLED",
            message="Cancelled remaining queue" if self._cancel_event.is_set() else f"Completed queue ({done} configuration(s) processed).",
        )

    def pause(self) -> Dict[str, Any]:
        self._pause_event.clear()
        self._update_state(paused=True, status="PAUSED", message="Training paused (will hold at next epoch boundary)")
        return self.get_state()

    def resume(self) -> Dict[str, Any]:
        self._cancel_event.clear()
        self._pause_event.set()
        self._update_state(paused=False, status="TRAINING", message="Resuming automated training queue...")
        self._start_queue_worker_if_idle()
        return self.get_state()

    def cancel(self) -> Dict[str, Any]:
        self._cancel_event.set()
        self._pause_event.set()
        cancelled_count = self.lab_db.cancel_pending_queue_items()
        self._update_state(cancelled=True, paused=False, message=f"Cancellation requested ({cancelled_count} queued items cancelled)")
        return self.get_state()

    # ------------------------------------------------------------------
    # 72-Configuration Coverage Matrix
    # ------------------------------------------------------------------
    def get_72_config_matrix(self) -> Dict[str, Any]:
        checkpoints = self.lab_db.list_checkpoints(limit=500)
        by_tuple: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for c in checkpoints:
            key = (c["symbol"], c["model_key"], c["timeframe"])
            if key not in by_tuple or c["is_active_for_prediction"]:
                by_tuple[key] = c

        queue_items = self.lab_db.list_queue_items(limit=200)
        q_by_tuple: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for q in queue_items:
            q_by_tuple[(q["symbol"], q["model_key"], q["timeframe"])] = q

        matrix = []
        counts = {"ready": 0, "pending": 0, "failed": 0, "not_trained": 0}
        for sym in TRAINING_ASSETS:
            for tf in SUPPORTED_TIMEFRAMES:
                for mk in ALL_MODEL_KEYS:
                    ck = by_tuple.get((sym, mk, tf))
                    qi = q_by_tuple.get((sym, mk, tf))
                    if ck and ck["status"] == "READY FOR PREDICTION":
                        status = "READY FOR PREDICTION"
                        counts["ready"] += 1
                    elif qi and qi["status"] in ("QUEUED", "DOWNLOADING", "PREPROCESSING", "TRAINING", "VALIDATING", "CHECKPOINT SAVED"):
                        status = qi["status"]
                        counts["pending"] += 1
                    elif qi and qi["status"] == "FAILED":
                        status = "FAILED"
                        counts["failed"] += 1
                    else:
                        status = "NOT TRAINED"
                        counts["not_trained"] += 1

                    matrix.append(
                        {
                            "symbol": sym,
                            "timeframe": tf,
                            "model_key": mk,
                            "model_name": MODEL_CATALOG[mk]["name"],
                            "status": status,
                            "checkpoint_id": ck["checkpoint_id"] if ck else None,
                            "version": ck["version"] if ck else None,
                            "test_mda": ck["test_metrics"].get("mda") if ck else None,
                            "test_rmse": ck["test_metrics"].get("rmse") if ck else None,
                            "device": ck["device"] if ck else None,
                        }
                    )

        return {
            "total_configurations": len(matrix),
            "counts": counts,
            "matrix": matrix,
            "orchestrator": self.get_state(),
        }
