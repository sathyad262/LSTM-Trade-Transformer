"""
Dedicated Model Lab & Training Studio Backend Service.

Provides genuine PyTorch execution for:
  1. Model Performance Overview & Architecture Catalog (all 6 architectures)
  2. Live Training Monitor with real epoch-by-epoch SQLite logs & hardware telemetry
  3. Sequential Multi-Model Benchmarking (memory-safe for 8 GB RAM / RTX 2050)
  4. Independent Real Ablation Studies (Full Hybrid vs No DVA vs No Cross-Attention vs Fixed Lookback)
  5. Chronological Expanding-Window Walk-Forward Validation
  6. Explainable AI: Genuine XGBoost+SHAP + Real PyTorch Transformer Self/Cross-Attention Extraction
  7. Persistent Experiment Tracker & Versioned Model Registry with Checkpoint Reload Verification
"""

from __future__ import annotations

import copy
import logging
import pickle
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.config import RANDOM_SEED, SAVED_MODELS_DIR, get_device
from app.data.binance_client import BinanceDataClient
from app.database.model_lab_db import ModelLabDatabase
from app.database.sqlite_db import SQLiteDatabase
from app.features.indicators import MODEL_FEATURE_COLUMNS, compute_all_indicators, get_valid_model_dataframe
from app.features.selector import select_features_xgboost_shap
from app.losses.dva_loss import MultiTaskDVALoss
from app.models.factory import MODEL_CATALOG, count_parameters, create_model
from app.models.layers import (
    MultiTaskPredictionHeads,
    SinusoidalPositionalEncoding,
    TransformerStreamBlock,
)
from app.preprocessing.pipeline import (
    FeatureScalerSuite,
    chronological_split_indices,
    clean_ohlcv_dataframe,
)
from app.training.automated_orchestrator import AutomatedTrainingOrchestrator
from app.training.trainer import (
    TrainingConfig,
    _make_loader,
    evaluate_predictions_metrics,
    get_hardware_telemetry,
    prepare_training_pipeline_data,
    set_reproducible_seed,
)
from app.training.walk_forward import run_expanding_walk_forward

logger = logging.getLogger(__name__)

MODEL_LAB_CKPT_DIR = SAVED_MODELS_DIR / "model_lab"
MODEL_LAB_CKPT_DIR.mkdir(parents=True, exist_ok=True)


class HybridLSTMNoCrossAttention(nn.Module):
    """
    Real ablation variant of Model D: runs the exact same parallel Transformer Encoder
    and BiLSTM streams, but replaces Bidirectional Cross-Attention with direct concatenation.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        num_heads: int = 4,
        hidden_size: int = 16,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, dropout=dropout)
        self.transformer_stream = TransformerStreamBlock(
            d_model=d_model, num_heads=num_heads, dropout=dropout, causal=True
        )
        self.lstm_stream = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.lstm_proj = nn.Linear(hidden_size * 2, d_model) if hidden_size * 2 != d_model else nn.Identity()
        self.norm_lstm = nn.LayerNorm(d_model)
        self.concat_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.heads = MultiTaskPredictionHeads(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_pe = self.pos_enc(self.input_proj(x))
        trans_feat = self.transformer_stream(x_pe)
        lstm_out, _ = self.lstm_stream(x_pe)
        lstm_feat = self.norm_lstm(x_pe + self.lstm_proj(lstm_out))
        fused = self.concat_fusion(torch.cat([trans_feat, lstm_feat], dim=-1))
        return self.heads(fused)


def _memory_aware_batch_size(requested: int) -> int:
    """Cap batch size cleanly on 8 GB RAM / 4 GB VRAM systems to prevent OOM."""
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024 ** 3)
    if avail_gb < 1.8:
        return min(requested, 16)
    if torch.cuda.is_available():
        try:
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_vram_gb <= 4.5:
                return min(requested, 32)
        except Exception:
            pass
    return max(8, min(requested, 64))


class ModelLabMonitorState:
    """Thread-safe live monitor state for active sequential Model Lab jobs."""

    def __init__(self):
        self._lock = threading.RLock()
        self._state: Dict[str, Any] = {
            "active": False,
            "job_type": "idle",
            "experiment_id": None,
            "model_key": None,
            "model_name": None,
            "symbol": None,
            "timeframe": None,
            "step_index": 0,
            "total_steps": 0,
            "current_epoch": 0,
            "total_epochs": 0,
            "progress_pct": 0.0,
            "train_loss": None,
            "val_loss": None,
            "best_val_loss": None,
            "learning_rate": None,
            "history": [],
            "status": "idle",
            "message": "Model Lab ready",
            "error": None,
            "hardware": get_hardware_telemetry(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)
            self._state["hardware"] = get_hardware_telemetry()
            self._state["updated_at"] = datetime.now(timezone.utc).isoformat()

    def get(self) -> Dict[str, Any]:
        with self._lock:
            snap = copy.deepcopy(self._state)
            snap["hardware"] = get_hardware_telemetry()
            return snap


class ModelLabService:
    """Self-contained Model Lab research engine with sequential execution guard."""

    def __init__(self, db: SQLiteDatabase, binance: BinanceDataClient):
        self.db = db
        self.binance = binance
        self.lab_db = ModelLabDatabase(db)
        self.orchestrator = AutomatedTrainingOrchestrator(lab_db=self.lab_db, binance=binance)
        self.monitor = ModelLabMonitorState()
        self._exec_lock = threading.Lock()
        self._worker_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Internal Core Training Engine (genuine PyTorch + SQLite logging)
    # ------------------------------------------------------------------
    def _fit_with_oom_guard(
        self,
        model: nn.Module,
        prep: Dict[str, Any],
        cfg: TrainingConfig,
        experiment_id: Optional[int],
        job_type: str,
        step_index: int = 1,
        total_steps: int = 1,
    ) -> Tuple[nn.Module, float, List[Dict[str, float]], torch.device]:
        device = get_device()
        batch_size = _memory_aware_batch_size(cfg.batch_size)
        criterion = MultiTaskDVALoss(
            alpha=cfg.alpha,
            beta=cfg.beta,
            gamma=cfg.gamma,
            eta=cfg.eta,
            huber_delta=cfg.huber_delta,
            lambda_base=cfg.lambda_base,
            lambda_max=cfg.lambda_max,
        )

        for _attempt in range(3):
            try:
                m = copy.deepcopy(model).to(device)
                optimizer = torch.optim.Adam(m.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

                train_loader = _make_loader(prep["train_pack"], batch_size=batch_size, shuffle=True)
                val_loader = _make_loader(prep["val_pack"], batch_size=64, shuffle=False)

                best_val = float("inf")
                best_wts = copy.deepcopy(m.state_dict())
                wait = 0
                history: List[Dict[str, float]] = []

                for ep in range(1, cfg.epochs + 1):
                    m.train()
                    tr_losses = []
                    for xb, yr, yreg, yvc, yvcont, yrisk, vp in train_loader:
                        optimizer.zero_grad(set_to_none=True)
                        out = m(xb.to(device))
                        loss, _ = criterion(
                            out,
                            {
                                "y_return": yr.to(device),
                                "y_regime": yreg.to(device),
                                "y_vol_class": yvc.to(device),
                                "y_vol_cont": yvcont.to(device),
                                "y_risk": yrisk.to(device),
                                "vol_proxy": vp.to(device),
                            },
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
                        optimizer.step()
                        tr_losses.append(float(loss.item()))

                    tr_loss = float(np.mean(tr_losses)) if tr_losses else 0.0

                    m.eval()
                    va_losses = []
                    with torch.inference_mode():
                        for xb, yr, yreg, yvc, yvcont, yrisk, vp in val_loader:
                            out = m(xb.to(device))
                            vloss, _ = criterion(
                                out,
                                {
                                    "y_return": yr.to(device),
                                    "y_regime": yreg.to(device),
                                    "y_vol_class": yvc.to(device),
                                    "y_vol_cont": yvcont.to(device),
                                    "y_risk": yrisk.to(device),
                                    "vol_proxy": vp.to(device),
                                },
                            )
                            va_losses.append(float(vloss.item()))
                    va_loss = float(np.mean(va_losses)) if va_losses else tr_loss
                    scheduler.step(va_loss)

                    lr_now = float(optimizer.param_groups[0]["lr"])
                    if va_loss < best_val:
                        best_val = va_loss
                        best_wts = copy.deepcopy(m.state_dict())
                        wait = 0
                    else:
                        wait += 1

                    row = {
                        "epoch": ep,
                        "train_loss": round(tr_loss, 5),
                        "val_loss": round(va_loss, 5),
                        "learning_rate": lr_now,
                    }
                    history.append(row)
                    if experiment_id is not None:
                        self.lab_db.append_training_log(experiment_id, ep, tr_loss, va_loss, lr_now)

                    base_pct = ((step_index - 1) / max(1, total_steps)) * 100.0
                    step_span = 100.0 / max(1, total_steps)
                    pct = round(min(99.0, base_pct + step_span * (ep / max(1, cfg.epochs))), 1)
                    self.monitor.update(
                        current_epoch=ep,
                        total_epochs=cfg.epochs,
                        progress_pct=pct,
                        train_loss=round(tr_loss, 5),
                        val_loss=round(va_loss, 5),
                        best_val_loss=round(best_val, 5),
                        learning_rate=lr_now,
                        history=list(history),
                        message=f"[{job_type} {step_index}/{total_steps}] {cfg.model_key} ep {ep}/{cfg.epochs} | tr={tr_loss:.4f} | va={va_loss:.4f}",
                    )

                    if wait >= cfg.patience:
                        break

                m.load_state_dict(best_wts)
                return m, best_val, history, device
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device.type == "cuda":
                    torch.cuda.empty_cache()
                    if batch_size > 16:
                        batch_size = 16
                    else:
                        device = torch.device("cpu")
                    continue
                raise

        raise RuntimeError("PyTorch training failed after CUDA OOM fallback attempts.")

    def _run_single_experiment_sync(
        self,
        cfg: TrainingConfig,
        experiment_type: str = "training",
        experiment_name: Optional[str] = None,
        step_index: int = 1,
        total_steps: int = 1,
        raw_df=None,
    ) -> Dict[str, Any]:
        set_reproducible_seed(cfg.seed)
        t0 = time.time()
        device_str = str(get_device())
        spec = MODEL_CATALOG[cfg.model_key]
        exp_name = experiment_name or f"{spec['name']} ({cfg.symbol} {cfg.timeframe})"

        if raw_df is None:
            raw_df, _ = self.binance.ensure_candles(cfg.symbol, cfg.timeframe, min_candles=900, refresh_if_stale=False)

        prep = prepare_training_pipeline_data(raw_df, cfg)
        input_dim = len(prep["selected_features"])
        hyperparams = {
            "d_model": cfg.d_model,
            "num_heads": cfg.num_heads,
            "hidden_size": cfg.hidden_size,
            "dropout": cfg.dropout,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "batch_size": _memory_aware_batch_size(cfg.batch_size),
            "epochs": cfg.epochs,
            "patience": cfg.patience,
            "scaler_mode": cfg.scaler_mode,
            "use_pacf_lookback": cfg.use_pacf_lookback,
            "lambda_base": cfg.lambda_base,
            "lambda_max": cfg.lambda_max,
        }

        exp_id = self.lab_db.create_experiment(
            experiment_name=exp_name,
            experiment_type=experiment_type,
            model_key=cfg.model_key,
            model_name=spec["name"],
            symbol=cfg.symbol,
            timeframe=cfg.timeframe,
            device=device_str,
            lookback=prep["lookback"],
            lookback_mode=prep["lookback_mode"],
            epochs_configured=cfg.epochs,
            hyperparameters=hyperparams,
        )

        self.monitor.update(
            active=True,
            job_type=experiment_type,
            experiment_id=exp_id,
            model_key=cfg.model_key,
            model_name=spec["name"],
            symbol=cfg.symbol,
            timeframe=cfg.timeframe,
            step_index=step_index,
            total_steps=total_steps,
            current_epoch=0,
            total_epochs=cfg.epochs,
            status="training",
            error=None,
            history=[],
        )

        try:
            model = create_model(
                cfg.model_key,
                input_dim=input_dim,
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                hidden_size=cfg.hidden_size,
                dropout=cfg.dropout,
            )
            trained_model, best_val, history, used_device = self._fit_with_oom_guard(
                model, prep, cfg, exp_id, experiment_type, step_index, total_steps
            )

            prices = prep["target_df"]["close"].values
            train_m, _ = evaluate_predictions_metrics(trained_model, prep["train_pack"], prep["scaler_suite"], prices, used_device)
            val_m, _ = evaluate_predictions_metrics(trained_model, prep["val_pack"], prep["scaler_suite"], prices, used_device)
            test_m, _ = evaluate_predictions_metrics(trained_model, prep["test_pack"], prep["scaler_suite"], prices, used_device)

            self.lab_db.save_experiment_metrics(exp_id, "train", train_m)
            self.lab_db.save_experiment_metrics(exp_id, "val", val_m)
            self.lab_db.save_experiment_metrics(exp_id, "test", test_m)

            # Save immutable versioned checkpoint & scaler
            ckpt_path = MODEL_LAB_CKPT_DIR / f"exp{exp_id}_{cfg.model_key}_{cfg.symbol}_{cfg.timeframe}.pt"
            scaler_path = MODEL_LAB_CKPT_DIR / f"exp{exp_id}_{cfg.model_key}_{cfg.symbol}_{cfg.timeframe}_scaler.pkl"
            with open(scaler_path, "wb") as sf:
                pickle.dump(prep["scaler_suite"], sf)

            payload = {
                "experiment_id": exp_id,
                "model_key": cfg.model_key,
                "symbol": cfg.symbol,
                "timeframe": cfg.timeframe,
                "input_dim": input_dim,
                "d_model": cfg.d_model,
                "num_heads": cfg.num_heads,
                "hidden_size": cfg.hidden_size,
                "dropout": cfg.dropout,
                "lookback": prep["lookback"],
                "lookback_mode": prep["lookback_mode"],
                "selected_features": prep["selected_features"],
                "scaler_path": str(scaler_path),
                "state_dict": trained_model.state_dict(),
            }
            torch.save(payload, ckpt_path)

            elapsed = round(time.time() - t0, 2)
            self.lab_db.complete_experiment(
                experiment_id=exp_id,
                status="completed",
                lookback=prep["lookback"],
                lookback_mode=prep["lookback_mode"],
                epochs_trained=len(history),
                best_val_loss=best_val,
                training_seconds=elapsed,
                selected_features=prep["selected_features"],
                checkpoint_path=str(ckpt_path),
            )

            version = self.lab_db.register_model_version(
                {
                    "experiment_id": exp_id,
                    "model_key": cfg.model_key,
                    "model_name": spec["name"],
                    "symbol": cfg.symbol,
                    "timeframe": cfg.timeframe,
                    "stage": "Staging",
                    "checkpoint_path": str(ckpt_path),
                    "scaler_path": str(scaler_path),
                    "parameter_count": count_parameters(trained_model),
                    "test_mda": test_m.get("mda", 0.0),
                    "test_rmse": test_m.get("rmse", 0.0),
                    "test_regime_acc": test_m.get("regime_accuracy", 0.0),
                    "device": str(used_device),
                }
            )

            return {
                "experiment_id": exp_id,
                "model_key": cfg.model_key,
                "version": version,
                "metrics": {"train": train_m, "val": val_m, "test": test_m},
                "best_val_loss": round(best_val, 5),
                "epochs_trained": len(history),
                "training_seconds": elapsed,
                "device": str(used_device),
                "checkpoint_path": str(ckpt_path),
            }
        except Exception as exc:
            elapsed = round(time.time() - t0, 2)
            self.lab_db.complete_experiment(
                experiment_id=exp_id,
                status="failed",
                lookback=prep["lookback"],
                lookback_mode=prep["lookback_mode"],
                epochs_trained=0,
                best_val_loss=None,
                training_seconds=elapsed,
                selected_features=prep["selected_features"],
                checkpoint_path=None,
                error_message=str(exc),
            )
            raise

    def _launch_sequential_job(self, job_type: str, target_fn) -> Dict[str, Any]:
        if not self._exec_lock.acquire(blocking=False):
            raise RuntimeError("Another Model Lab experiment is already running. Jobs run sequentially to protect RAM/VRAM.")

        self.monitor.update(
            active=True,
            job_type=job_type,
            status="preparing",
            progress_pct=2.0,
            current_epoch=0,
            total_epochs=0,
            history=[],
            error=None,
            message=f"Preparing {job_type} job (preprocessing, SHAP & PACF)...",
        )

        def _runner():
            try:
                target_fn()
                self.monitor.update(active=False, status="completed", progress_pct=100.0)
            except Exception as exc:
                logger.exception("Model Lab %s failed", job_type)
                self.monitor.update(active=False, status="failed", error=str(exc), message=f"{job_type} failed: {exc}")
            finally:
                self._exec_lock.release()

        self._worker_thread = threading.Thread(target=_runner, daemon=True)
        self._worker_thread.start()
        return {"started": True, "job_type": job_type, "monitor": self.monitor.get()}

    # ------------------------------------------------------------------
    # Public Job Starters (Training, Benchmark, Ablation, Walk-Forward)
    # ------------------------------------------------------------------
    def start_training(self, cfg: TrainingConfig, experiment_name: Optional[str] = None, blocking: bool = False) -> Dict[str, Any]:
        if cfg.model_key not in MODEL_CATALOG:
            raise ValueError(f"Unknown model_key: {cfg.model_key}")

        if blocking:
            with self._exec_lock:
                res = self._run_single_experiment_sync(cfg, "training", experiment_name)
                self.monitor.update(
                    active=False,
                    status="completed",
                    progress_pct=100.0,
                    message=f"Completed {cfg.model_key} (Test MDA: {res['metrics']['test'].get('mda', 0)}%)",
                )
                return res

        def _job():
            res = self._run_single_experiment_sync(cfg, "training", experiment_name)
            self.monitor.update(
                message=f"Completed {cfg.model_key} in {res['training_seconds']}s | Test MDA: {res['metrics']['test'].get('mda', 0)}%"
            )

        return self._launch_sequential_job("training", _job)

    def start_benchmark(
        self,
        symbol: str,
        timeframe: str,
        model_keys: List[str],
        epochs: int = 20,
        batch_size: int = 32,
        use_pacf_lookback: bool = True,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        valid_keys = [k for k in model_keys if k in MODEL_CATALOG]
        if not valid_keys:
            raise ValueError("Provide at least one valid model key for benchmarking.")

        def _run_all() -> List[Dict[str, Any]]:
            raw_df, _ = self.binance.ensure_candles(symbol, timeframe, min_candles=900, refresh_if_stale=False)
            results = []
            for idx, mkey in enumerate(valid_keys, start=1):
                cfg = TrainingConfig(
                    symbol=symbol,
                    timeframe=timeframe,
                    model_key=mkey,
                    epochs=epochs,
                    patience=6,
                    batch_size=batch_size,
                    use_pacf_lookback=use_pacf_lookback,
                )
                res = self._run_single_experiment_sync(
                    cfg,
                    experiment_type="benchmark",
                    experiment_name=f"Benchmark: {MODEL_CATALOG[mkey]['name']}",
                    step_index=idx,
                    total_steps=len(valid_keys),
                    raw_df=raw_df,
                )
                results.append(res)
            self.monitor.update(
                message=f"Benchmark complete for {len(valid_keys)} architectures on {symbol} ({timeframe})."
            )
            return results

        if blocking:
            with self._exec_lock:
                out = _run_all()
                self.monitor.update(active=False, status="completed", progress_pct=100.0)
                return {"completed": True, "runs": out}

        return self._launch_sequential_job("benchmark", _run_all)

    def start_ablation(
        self,
        symbol: str,
        timeframe: str,
        epochs: int = 18,
        batch_size: int = 32,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        """Run 4 independent real PyTorch ablation experiments sequentially."""

        def _run_ablation_suite() -> List[Dict[str, Any]]:
            study_id = f"abl_{uuid.uuid4().hex[:8]}"
            raw_df, _ = self.binance.ensure_candles(symbol, timeframe, min_candles=900, refresh_if_stale=False)

            variants = [
                {
                    "key": "full_hybrid_dva_pacf",
                    "label": "Full Hybrid (Trans-LSTM + DVA + PACF)",
                    "description": "Complete proposed architecture with Bidirectional Cross-Attention, Dynamic DVA Loss, and PACF adaptive lookback.",
                    "model_key": "hybrid_lstm",
                    "use_pacf": True,
                    "lambda_base": 0.1,
                    "lambda_max": 1.5,
                    "no_cross_attn": False,
                },
                {
                    "key": "no_dva_directional_loss",
                    "label": "Without DVA Directional Penalty (Huber Only)",
                    "description": "Ablates the directional penalty term (lambda = 0) to measure DVA impact on directional accuracy.",
                    "model_key": "hybrid_lstm",
                    "use_pacf": True,
                    "lambda_base": 0.0,
                    "lambda_max": 0.0,
                    "no_cross_attn": False,
                },
                {
                    "key": "no_cross_attention",
                    "label": "Without Bidirectional Cross-Attention (Concat Only)",
                    "description": "Removes T<->L Cross-Attention and fuses Transformer + BiLSTM via plain linear concatenation.",
                    "model_key": "hybrid_lstm",
                    "use_pacf": True,
                    "lambda_base": 0.1,
                    "lambda_max": 1.5,
                    "no_cross_attn": True,
                },
                {
                    "key": "fixed_lookback_60",
                    "label": "Fixed 60-Candle Lookback (No PACF)",
                    "description": "Replaces PACF volatility-memory lookback with a static 60-candle context window.",
                    "model_key": "hybrid_lstm",
                    "use_pacf": False,
                    "lambda_base": 0.1,
                    "lambda_max": 1.5,
                    "no_cross_attn": False,
                },
            ]

            saved_rows = []
            for idx, v in enumerate(variants, start=1):
                set_reproducible_seed(RANDOM_SEED)
                t0 = time.time()
                cfg = TrainingConfig(
                    symbol=symbol,
                    timeframe=timeframe,
                    model_key=v["model_key"],
                    epochs=epochs,
                    patience=6,
                    batch_size=batch_size,
                    lookback=60,
                    use_pacf_lookback=v["use_pacf"],
                    lambda_base=v["lambda_base"],
                    lambda_max=v["lambda_max"],
                )
                prep = prepare_training_pipeline_data(raw_df, cfg)
                input_dim = len(prep["selected_features"])

                self.monitor.update(
                    active=True,
                    job_type="ablation",
                    model_key=v["key"],
                    model_name=v["label"],
                    symbol=symbol,
                    timeframe=timeframe,
                    step_index=idx,
                    total_steps=len(variants),
                    status="running_ablation",
                    history=[],
                    error=None,
                )

                if v["no_cross_attn"]:
                    model: nn.Module = HybridLSTMNoCrossAttention(
                        input_dim=input_dim, d_model=cfg.d_model, num_heads=cfg.num_heads,
                        hidden_size=cfg.hidden_size, dropout=cfg.dropout,
                    )
                else:
                    model = create_model(
                        v["model_key"], input_dim=input_dim, d_model=cfg.d_model,
                        num_heads=cfg.num_heads, hidden_size=cfg.hidden_size, dropout=cfg.dropout,
                    )

                trained, best_val, _, used_dev = self._fit_with_oom_guard(
                    model, prep, cfg, None, "ablation", idx, len(variants)
                )
                prices = prep["target_df"]["close"].values
                test_m, _ = evaluate_predictions_metrics(trained, prep["test_pack"], prep["scaler_suite"], prices, used_dev)
                elapsed = round(time.time() - t0, 2)

                row_payload = {
                    "study_id": study_id,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "variant_key": v["key"],
                    "variant_label": v["label"],
                    "description": v["description"],
                    "model_key": v["model_key"],
                    "lookback": prep["lookback"],
                    "best_val_loss": round(best_val, 5),
                    "test_mae": test_m.get("mae", 0.0),
                    "test_rmse": test_m.get("rmse", 0.0),
                    "test_r2": test_m.get("r2", 0.0),
                    "test_mda": test_m.get("mda", 0.0),
                    "test_regime_acc": test_m.get("regime_accuracy", 0.0),
                    "test_regime_f1": test_m.get("regime_f1", 0.0),
                    "training_seconds": elapsed,
                    "device": str(used_dev),
                    "config": {
                        "use_pacf": v["use_pacf"],
                        "lambda_max": v["lambda_max"],
                        "cross_attention": not v["no_cross_attn"],
                        "epochs": epochs,
                    },
                }
                row_id = self.lab_db.save_ablation_result(row_payload)
                row_payload["id"] = row_id
                saved_rows.append(row_payload)

            self.monitor.update(message=f"Ablation study {study_id} completed ({len(saved_rows)} variants).")
            return saved_rows

        if blocking:
            with self._exec_lock:
                rows = _run_ablation_suite()
                self.monitor.update(active=False, status="completed", progress_pct=100.0)
                return {"completed": True, "results": rows}

        return self._launch_sequential_job("ablation", _run_ablation_suite)

    def start_walk_forward(
        self,
        symbol: str,
        timeframe: str,
        model_key: str = "hybrid_lstm",
        n_folds: int = 3,
        fold_epochs: int = 14,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        if model_key not in MODEL_CATALOG:
            raise ValueError(f"Unsupported model_key: {model_key}")

        def _run_wf() -> Dict[str, Any]:
            t0 = time.time()
            raw_df, _ = self.binance.ensure_candles(symbol, timeframe, min_candles=900, refresh_if_stale=False)
            self.monitor.update(
                active=True,
                job_type="walk_forward",
                model_key=model_key,
                model_name=MODEL_CATALOG[model_key]["name"],
                symbol=symbol,
                timeframe=timeframe,
                step_index=1,
                total_steps=n_folds,
                progress_pct=25.0,
                status="running_walk_forward",
                error=None,
                message=f"Running {n_folds}-fold expanding walk-forward for {MODEL_CATALOG[model_key]['name']}...",
            )
            cfg = TrainingConfig(
                symbol=symbol,
                timeframe=timeframe,
                model_key=model_key,
                epochs=fold_epochs,
                patience=5,
                batch_size=_memory_aware_batch_size(32),
            )
            wf = run_expanding_walk_forward(raw_df, cfg, n_folds=n_folds, fold_epochs=fold_epochs)
            elapsed = round(time.time() - t0, 2)
            agg = wf["aggregate"]
            payload = {
                "symbol": symbol,
                "timeframe": timeframe,
                "model_key": model_key,
                "model_name": MODEL_CATALOG[model_key]["name"],
                "n_folds": wf["n_folds"],
                "mean_rmse": agg["mean_rmse"],
                "mean_mae": agg["mean_mae"],
                "mean_mda": agg["mean_mda"],
                "mean_regime_accuracy": agg["mean_regime_accuracy"],
                "folds": wf["folds"],
                "device": str(get_device()),
                "training_seconds": elapsed,
            }
            wf_id = self.lab_db.save_walk_forward_result(payload)
            payload["id"] = wf_id
            self.monitor.update(
                progress_pct=100.0,
                message=f"Walk-forward complete ({wf['n_folds']} folds, Mean MDA: {agg['mean_mda']}%).",
            )
            return payload

        if blocking:
            with self._exec_lock:
                res = _run_wf()
                self.monitor.update(active=False, status="completed", progress_pct=100.0)
                return res

        return self._launch_sequential_job("walk_forward", _run_wf)

    # ------------------------------------------------------------------
    # Explainable AI: Genuine SHAP + Real PyTorch Attention Extraction
    # ------------------------------------------------------------------
    def _find_checkpoint_for_attention(self, symbol: str, timeframe: str, model_key: str) -> Optional[Path]:
        # 1. Check Model Lab version registry first
        versions = self.lab_db.list_model_versions(symbol=symbol, timeframe=timeframe, limit=30)
        for v in versions:
            if v["model_key"] == model_key and Path(v["checkpoint_path"]).exists():
                return Path(v["checkpoint_path"])
        # 2. Check existing saved model_runs (read-only) so already-trained models work seamlessly
        run = self.db.get_latest_model_run(model_key, symbol, timeframe)
        if run and Path(run["checkpoint_path"]).exists():
            return Path(run["checkpoint_path"])
        return None

    def get_explainability(self, symbol: str, timeframe: str, model_key: str = "hybrid_lstm") -> Dict[str, Any]:
        raw_df, source = self.binance.ensure_candles(symbol, timeframe, min_candles=700, refresh_if_stale=False)
        cleaned, _ = clean_ohlcv_dataframe(raw_df)
        ind = compute_all_indicators(cleaned)
        valid = get_valid_model_dataframe(ind)

        # 1. Real XGBoost + SHAP TreeExplainer on training slice
        train_end, _ = chronological_split_indices(len(valid) - 1, train_ratio=0.70, val_ratio=0.15)
        next_ret = np.log(valid["close"].shift(-1) / valid["close"]).iloc[:train_end]
        candidate_cols = [c for c in MODEL_FEATURE_COLUMNS if c in valid.columns]
        shap_res = select_features_xgboost_shap(valid.iloc[:train_end][candidate_cols], next_ret.values)

        # 2. Real PyTorch Transformer Self-Attention & Cross-Attention Extraction
        ckpt_path = self._find_checkpoint_for_attention(symbol, timeframe, model_key)
        attention_payload: Dict[str, Any] = {
            "available": False,
            "model_key": model_key,
            "checkpoint_path": None,
            "message": f"No trained {model_key} checkpoint found for {symbol} ({timeframe}). Train this model in Model Lab to extract real attention weights.",
            "self_attention_lags": [],
            "cross_t2r_lags": [],
            "cross_r2t_lags": [],
            "head_entropy": None,
        }

        if ckpt_path is not None:
            device = get_device()
            bundle = torch.load(ckpt_path, map_location=device, weights_only=False)
            scaler_path = Path(bundle["scaler_path"])
            if scaler_path.exists():
                with open(scaler_path, "rb") as sf:
                    scaler: FeatureScalerSuite = pickle.load(sf)
                model = create_model(
                    model_key=bundle["model_key"],
                    input_dim=int(bundle["input_dim"]),
                    d_model=int(bundle["d_model"]),
                    num_heads=int(bundle["num_heads"]),
                    hidden_size=int(bundle["hidden_size"]),
                    dropout=float(bundle["dropout"]),
                )
                model.load_state_dict(bundle["state_dict"])
                model.to(device)
                model.eval()

                lookback = int(bundle["lookback"])
                sel_feats = list(bundle["selected_features"])
                if len(valid) >= lookback:
                    X_seq = scaler.transform_X(valid[sel_feats].tail(lookback).values.astype(np.float64))
                    x_t = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0).to(device)

                    with torch.inference_mode():
                        self_attn_vec = None
                        t2r_vec = None
                        r2t_vec = None

                        if hasattr(model, "transformer_stream") and hasattr(model, "pos_enc"):
                            x_pe = model.pos_enc(model.input_proj(x_t))
                            seq_len = x_pe.size(1)
                            causal_mask = torch.triu(
                                torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=x_pe.dtype),
                                diagonal=1,
                            )
                            _, sa_weights = model.transformer_stream.self_attn(
                                x_pe, x_pe, x_pe, attn_mask=causal_mask, need_weights=True, average_attn_weights=True
                            )
                            # Last timestep's attention distribution over all lookback candles
                            self_attn_vec = sa_weights[0, -1, :].cpu().numpy()

                            if hasattr(model, "cross_fusion"):
                                trans_feat = model.transformer_stream(x_pe)
                                if hasattr(model, "lstm_stream"):
                                    r_out, _ = model.lstm_stream(x_pe)
                                    recur_feat = model.norm_lstm(x_pe + model.lstm_proj(r_out))
                                elif hasattr(model, "gru_stream"):
                                    r_out, _ = model.gru_stream(x_pe)
                                    recur_feat = model.norm_gru(x_pe + model.gru_proj(r_out))
                                else:
                                    recur_feat = trans_feat

                                _, w_t2r = model.cross_fusion.cross_t2r(
                                    query=recur_feat, key=trans_feat, value=trans_feat,
                                    need_weights=True, average_attn_weights=True,
                                )
                                _, w_r2t = model.cross_fusion.cross_r2t(
                                    query=trans_feat, key=recur_feat, value=recur_feat,
                                    need_weights=True, average_attn_weights=True,
                                )
                                t2r_vec = w_t2r[0, -1, :].cpu().numpy()
                                r2t_vec = w_r2t[0, -1, :].cpu().numpy()
                        elif hasattr(model, "blocks"):
                            x_pe = model.pos_enc(model.input_proj(x_t))
                            seq_len = x_pe.size(1)
                            causal_mask = torch.triu(
                                torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=x_pe.dtype),
                                diagonal=1,
                            )
                            _, sa_weights = model.blocks[0].self_attn(
                                x_pe, x_pe, x_pe, attn_mask=causal_mask, need_weights=True, average_attn_weights=True
                            )
                            self_attn_vec = sa_weights[0, -1, :].cpu().numpy()

                    if self_attn_vec is not None:
                        L = len(self_attn_vec)
                        probs = np.clip(self_attn_vec, 1e-9, 1.0)
                        entropy = float(-np.sum(probs * np.log(probs)) / max(np.log(L), 1e-6))
                        attention_payload = {
                            "available": True,
                            "model_key": model_key,
                            "checkpoint_path": str(ckpt_path),
                            "lookback": L,
                            "message": f"Extracted genuine Multi-Head Attention weights from {ckpt_path.name}",
                            "normalized_entropy": round(entropy, 4),
                            "self_attention_lags": [
                                {"lag": f"t-{L - 1 - i}" if i < L - 1 else "t", "weight": round(float(self_attn_vec[i]), 5)}
                                for i in range(L)
                            ],
                            "cross_t2r_lags": [
                                {"lag": f"t-{L - 1 - i}" if i < L - 1 else "t", "weight": round(float(t2r_vec[i]), 5)}
                                for i in range(L)
                            ]
                            if t2r_vec is not None
                            else [],
                            "cross_r2t_lags": [
                                {"lag": f"t-{L - 1 - i}" if i < L - 1 else "t", "weight": round(float(r2t_vec[i]), 5)}
                                for i in range(L)
                            ]
                            if r2t_vec is not None
                            else [],
                        }
                    else:
                        attention_payload["message"] = (
                            f"{MODEL_CATALOG[model_key]['name']} has no Transformer attention layer; "
                            f"select Transformer, Hybrid Transformer-LSTM, or Hybrid Transformer-GRU for attention extraction."
                        )

        return {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "data_source": source,
            "shap": shap_res,
            "attention": attention_payload,
        }

    # ------------------------------------------------------------------
    # Read / Query Endpoints (Overview, Benchmark, Registry, Experiments)
    # ------------------------------------------------------------------
    def get_overview(self, symbol: str, timeframe: str) -> Dict[str, Any]:
        models = self.lab_db.list_registered_models()
        experiments = self.lab_db.list_experiments(symbol=symbol, timeframe=timeframe, limit=100)
        versions = self.lab_db.list_model_versions(symbol=symbol, timeframe=timeframe, limit=100)
        ablation = self.lab_db.list_ablation_results(symbol=symbol, timeframe=timeframe, limit=20)
        walk_forward = self.lab_db.list_walk_forward_results(symbol=symbol, timeframe=timeframe, limit=10)

        completed_exps = [e for e in experiments if e["status"] == "completed" and e["metrics"].get("test")]
        best_mda_exp = max(completed_exps, key=lambda e: e["metrics"]["test"]["mda"], default=None)
        best_rmse_exp = min(completed_exps, key=lambda e: e["metrics"]["test"]["rmse"], default=None)

        # Also incorporate pre-existing model_runs (read-only) into benchmark awareness if no Model Lab experiments yet
        legacy_runs = self.db.list_model_runs(symbol=symbol, timeframe=timeframe, limit=20)

        return {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "hardware": get_hardware_telemetry(),
            "registered_architectures": len(models),
            "total_experiments": len(experiments),
            "completed_experiments": len(completed_exps),
            "registered_versions": len(versions),
            "production_versions": sum(1 for v in versions if v["stage"] == "Production"),
            "ablation_runs": len(ablation),
            "walk_forward_runs": len(walk_forward),
            "legacy_trained_runs": len(legacy_runs),
            "best_mda": {
                "value": best_mda_exp["metrics"]["test"]["mda"],
                "model_name": best_mda_exp["model_name"],
                "experiment_id": best_mda_exp["id"],
            }
            if best_mda_exp
            else None,
            "best_rmse": {
                "value": best_rmse_exp["metrics"]["test"]["rmse"],
                "model_name": best_rmse_exp["model_name"],
                "experiment_id": best_rmse_exp["id"],
            }
            if best_rmse_exp
            else None,
            "monitor": self.monitor.get(),
        }

    def get_benchmark_leaderboard(self, symbol: str, timeframe: str) -> Dict[str, Any]:
        experiments = self.lab_db.list_experiments(symbol=symbol, timeframe=timeframe, limit=100)
        best_by_model: Dict[str, Dict[str, Any]] = {}
        for exp in experiments:
            if exp["status"] != "completed" or not exp["metrics"].get("test"):
                continue
            k = exp["model_key"]
            if k not in best_by_model:
                best_by_model[k] = exp

        rows = []
        for k, exp in best_by_model.items():
            t = exp["metrics"]["test"]
            v = exp["metrics"].get("val", {})
            rows.append(
                {
                    "experiment_id": exp["id"],
                    "model_key": k,
                    "model_name": exp["model_name"],
                    "category": MODEL_CATALOG[k]["category"],
                    "fusion": MODEL_CATALOG[k]["fusion"],
                    "lookback": exp["lookback"],
                    "lookback_mode": exp["lookback_mode"],
                    "device": exp["device"],
                    "training_seconds": exp["training_seconds"],
                    "test_mae": t["mae"],
                    "test_rmse": t["rmse"],
                    "test_mape": t["mape"],
                    "test_r2": t["r2"],
                    "test_mda": t["mda"],
                    "test_regime_accuracy": t["regime_accuracy"],
                    "test_regime_f1": t["regime_f1"],
                    "val_mda": v.get("mda"),
                    "created_at": exp["created_at"],
                }
            )
        rows.sort(key=lambda r: (-r["test_mda"], r["test_rmse"]))
        return {"symbol": symbol.upper(), "timeframe": timeframe, "leaderboard": rows}

    def verify_checkpoint_reload(self, version_id: int) -> Dict[str, Any]:
        ver = self.lab_db.get_model_version(version_id)
        if not ver:
            raise FileNotFoundError(f"Model version {version_id} not found.")
        ckpt_path = Path(ver["checkpoint_path"])
        scaler_path = Path(ver["scaler_path"])
        if not ckpt_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("Checkpoint or scaler file missing on disk.")

        device = get_device()
        bundle = torch.load(ckpt_path, map_location=device, weights_only=False)
        with open(scaler_path, "rb") as sf:
            scaler = pickle.load(sf)

        model = create_model(
            model_key=bundle["model_key"],
            input_dim=int(bundle["input_dim"]),
            d_model=int(bundle["d_model"]),
            num_heads=int(bundle["num_heads"]),
            hidden_size=int(bundle["hidden_size"]),
            dropout=float(bundle["dropout"]),
        )
        model.load_state_dict(bundle["state_dict"])
        model.to(device)
        model.eval()

        # Run real dummy forward pass to verify tensor integrity
        dummy = torch.zeros(1, int(bundle["lookback"]), int(bundle["input_dim"]), device=device)
        with torch.inference_mode():
            out = model(dummy)

        return {
            "verified": True,
            "version_id": version_id,
            "version_tag": ver["version_tag"],
            "model_key": bundle["model_key"],
            "parameter_count": count_parameters(model),
            "scaler_fitted": bool(getattr(scaler, "is_fitted", False)),
            "device": str(device),
            "output_keys": list(out.keys()),
            "checkpoint_bytes": ckpt_path.stat().st_size,
        }
