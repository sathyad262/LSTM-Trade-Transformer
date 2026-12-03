"""
Multi-Horizon (5m / 15m / 30m) Training, Evaluation & Walk-Forward Validation Pipeline.

Saves all artifacts under:
  backend/saved_models/multi_horizon/<SYMBOL>/
    - model_weights.pt
    - feature_scaler.pkl
    - config.json
"""

from __future__ import annotations

import copy
import json
import logging
import pickle
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

from app.config import MULTI_HORIZON_MODELS_DIR, RANDOM_SEED, get_device
from app.models.multi_horizon_transformer_lstm import (
    MultiHorizonTransformerLSTM,
    WeightedMultiHorizonHuberLoss,
)
from app.preprocessing.multi_horizon import (
    HORIZON_KEYS,
    MULTI_HORIZON_FEATURES,
    MultiHorizonFeatureScaler,
    MultiHorizonSplitPack,
    add_multi_horizon_targets,
    build_multi_horizon_sequences,
    clean_and_engineer_1m_features,
    prepare_multi_horizon_splits,
)
from app.training.trainer import get_hardware_telemetry, set_reproducible_seed

logger = logging.getLogger(__name__)

MODEL_VERSION = "1.0.0"
MODEL_DISPLAY_NAME = "Hybrid Transformer-LSTM Multi-Horizon"


@dataclass
class MultiHorizonTrainingConfig:
    symbol: str = "BTCUSDT"
    seq_len: int = 60
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    d_model: int = 32
    num_heads: int = 4
    num_encoder_layers: int = 2
    lstm_hidden_size: int = 16
    dropout: float = 0.2
    early_stopping_patience: int = 8
    huber_delta: float = 1.0
    w5: float = 1.0 / 3.0
    w15: float = 1.0 / 3.0
    w30: float = 1.0 / 3.0
    run_walk_forward: bool = True
    walk_forward_folds: int = 3
    seed: int = RANDOM_SEED


class MultiHorizonStatusTracker:
    """Thread-safe tracker for non-blocking background multi-horizon training."""

    def __init__(self):
        self._lock = threading.RLock()
        self._state: Dict[str, Any] = {
            "is_training": False,
            "status": "idle",
            "symbol": "BTCUSDT",
            "epoch": 0,
            "total_epochs": 0,
            "progress_pct": 0.0,
            "training_loss": None,
            "validation_loss": None,
            "best_val_loss": None,
            "last_trained_at": None,
            "device": str(get_device()),
            "model_version": MODEL_VERSION,
            "history": [],
            "message": "Ready",
            "error": None,
        }

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)

    def get(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)


def get_artifact_dir(symbol: str) -> Path:
    d = MULTI_HORIZON_MODELS_DIR / symbol.upper()
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_saved_multi_horizon_metadata(symbol: str = "BTCUSDT") -> Optional[Dict[str, Any]]:
    cfg_path = get_artifact_dir(symbol) / "config.json"
    weights_path = get_artifact_dir(symbol) / "model_weights.pt"
    scaler_path = get_artifact_dir(symbol) / "feature_scaler.pkl"
    if not (cfg_path.exists() and weights_path.exists() and scaler_path.exists()):
        return None
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _evaluate_horizon_metrics(
    model: MultiHorizonTransformerLSTM,
    pack: MultiHorizonSplitPack,
    scaler: MultiHorizonFeatureScaler,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Compute genuine per-horizon MAE (USD), RMSE (USD), log-return MAE, and Directional Accuracy (%)."""
    if len(pack.X) == 0:
        return {}

    model.eval()
    loader = DataLoader(TensorDataset(torch.tensor(pack.X, dtype=torch.float32)), batch_size=64, shuffle=False)
    preds_scaled_list = []
    with torch.inference_mode():
        for (xb,) in loader:
            preds_scaled_list.append(model(xb.to(device)).cpu().numpy())

    preds_scaled = np.concatenate(preds_scaled_list, axis=0)
    preds_log_ret = np.clip(scaler.inverse_transform_y(preds_scaled), -0.20, 0.20)
    actual_log_ret = pack.y_raw  # (N, 3)

    metrics: Dict[str, Dict[str, float]] = {}
    for idx, key in enumerate(HORIZON_KEYS):
        p_ref = pack.ref_prices
        pred_price = p_ref * np.exp(preds_log_ret[:, idx])
        actual_price = p_ref * np.exp(actual_log_ret[:, idx])

        mae_usd = float(mean_absolute_error(actual_price, pred_price))
        rmse_usd = float(np.sqrt(mean_squared_error(actual_price, pred_price)))
        mae_ret_bps = float(mean_absolute_error(actual_log_ret[:, idx], preds_log_ret[:, idx]) * 10000.0)

        # Directional accuracy strictly on non-zero realized returns
        nonzero = actual_log_ret[:, idx] != 0
        if np.any(nonzero):
            da = float(np.mean(np.sign(preds_log_ret[nonzero, idx]) == np.sign(actual_log_ret[nonzero, idx])) * 100.0)
        else:
            da = 50.0

        metrics[key] = {
            "mae": round(mae_usd, 4),
            "rmse": round(rmse_usd, 4),
            "directional_accuracy": round(da, 2),
            "mae_return_bps": round(mae_ret_bps, 2),
            "n_samples": int(len(actual_price)),
        }
    return metrics


def _train_single_model(
    train_pack: MultiHorizonSplitPack,
    val_pack: MultiHorizonSplitPack,
    cfg: MultiHorizonTrainingConfig,
    device: torch.device,
    on_epoch: Optional[Callable[[int, float, float, float], None]] = None,
) -> Tuple[MultiHorizonTransformerLSTM, float, List[Dict[str, float]], torch.device]:
    """Train with automatic CUDA OOM fallback to smaller batch size or CPU."""
    current_device = device
    current_batch = cfg.batch_size

    for attempt in range(3):
        try:
            model = MultiHorizonTransformerLSTM(
                input_dim=train_pack.X.shape[2],
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                num_encoder_layers=cfg.num_encoder_layers,
                lstm_hidden_size=cfg.lstm_hidden_size,
                dropout=cfg.dropout,
            ).to(current_device)

            criterion = WeightedMultiHorizonHuberLoss(
                w5=cfg.w5, w15=cfg.w15, w30=cfg.w30, delta=cfg.huber_delta
            )
            optimizer = torch.optim.Adam(
                model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=3
            )

            tr_loader = DataLoader(
                TensorDataset(
                    torch.tensor(train_pack.X, dtype=torch.float32),
                    torch.tensor(train_pack.y_scaled, dtype=torch.float32),
                ),
                batch_size=current_batch,
                shuffle=True,
            )
            va_loader = DataLoader(
                TensorDataset(
                    torch.tensor(val_pack.X, dtype=torch.float32),
                    torch.tensor(val_pack.y_scaled, dtype=torch.float32),
                ),
                batch_size=64,
                shuffle=False,
            )

            best_val = float("inf")
            best_wts = copy.deepcopy(model.state_dict())
            wait = 0
            history: List[Dict[str, float]] = []

            for ep in range(1, cfg.epochs + 1):
                model.train()
                tr_losses = []
                for xb, yb in tr_loader:
                    optimizer.zero_grad(set_to_none=True)
                    preds = model(xb.to(current_device))
                    loss = criterion(preds, yb.to(current_device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    tr_losses.append(float(loss.item()))

                tr_loss = float(np.mean(tr_losses)) if tr_losses else 0.0

                model.eval()
                va_losses = []
                with torch.inference_mode():
                    for xb, yb in va_loader:
                        preds = model(xb.to(current_device))
                        va_losses.append(float(criterion(preds, yb.to(current_device)).item()))
                va_loss = float(np.mean(va_losses)) if va_losses else tr_loss
                scheduler.step(va_loss)

                if va_loss < best_val:
                    best_val = va_loss
                    best_wts = copy.deepcopy(model.state_dict())
                    wait = 0
                else:
                    wait += 1

                history.append(
                    {
                        "epoch": ep,
                        "train_loss": round(tr_loss, 6),
                        "val_loss": round(va_loss, 6),
                        "lr": float(optimizer.param_groups[0]["lr"]),
                    }
                )
                if on_epoch:
                    on_epoch(ep, tr_loss, va_loss, best_val)

                if wait >= cfg.early_stopping_patience:
                    break

            model.load_state_dict(best_wts)
            return model, best_val, history, current_device

        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and current_device.type == "cuda":
                torch.cuda.empty_cache()
                if current_batch > 16:
                    current_batch = 16
                    logger.warning("CUDA OOM during multi-horizon training; reducing batch_size to 16.")
                else:
                    current_device = torch.device("cpu")
                    logger.warning("CUDA OOM persists; falling back to CPU for multi-horizon training.")
                continue
            raise

    raise RuntimeError("Failed to train multi-horizon model after OOM retries.")


def run_multi_horizon_walk_forward(
    raw_1m_df: pd.DataFrame,
    cfg: MultiHorizonTrainingConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Chronological expanding-window walk-forward validation across 5m, 15m, and 30m horizons."""
    feat_df, _ = clean_and_engineer_1m_features(raw_1m_df)
    target_df = add_multi_horizon_targets(feat_df)
    n = len(target_df)
    if n < cfg.seq_len + 300:
        return {"n_folds": 0, "folds": [], "aggregate": {}}

    X_all = target_df[MULTI_HORIZON_FEATURES].values.astype(np.float64)
    y_all = target_df[["target_r_5", "target_r_15", "target_r_30"]].values.astype(np.float64)
    ref_prices = target_df["close"].values.astype(np.float64)
    ref_times = target_df["open_time"].values.astype(np.int64)
    close_times = (
        target_df["close_time"].values.astype(np.int64)
        if "close_time" in target_df.columns
        else ref_times + 59_999
    )

    n_folds = max(2, cfg.walk_forward_folds)
    init_train = int(n * 0.55)
    fold_step = max(80, (n - init_train) // n_folds)

    fold_cfg = copy.deepcopy(cfg)
    fold_cfg.epochs = min(15, cfg.epochs)
    fold_cfg.early_stopping_patience = 5

    folds_out = []
    agg_collect: Dict[str, Dict[str, List[float]]] = {
        h: {"mae": [], "rmse": [], "directional_accuracy": []} for h in HORIZON_KEYS
    }

    for f_idx in range(n_folds):
        tr_end = init_train + f_idx * fold_step
        te_end = min(n, tr_end + fold_step)
        va_start = int(tr_end * 0.85)
        if te_end - tr_end < 40 or va_start < cfg.seq_len + 50:
            break

        scaler = MultiHorizonFeatureScaler(MULTI_HORIZON_FEATURES)
        scaler.fit(X_all[:va_start], y_all[:va_start])
        X_sc = scaler.transform_X(X_all)
        y_sc = scaler.transform_y(y_all)

        tr_pack = build_multi_horizon_sequences(X_sc, y_sc, y_all, ref_prices, ref_times, close_times, cfg.seq_len, 0, max(cfg.seq_len, va_start - 30))
        va_pack = build_multi_horizon_sequences(X_sc, y_sc, y_all, ref_prices, ref_times, close_times, cfg.seq_len, va_start, max(va_start + 1, tr_end - 30))
        te_pack = build_multi_horizon_sequences(X_sc, y_sc, y_all, ref_prices, ref_times, close_times, cfg.seq_len, tr_end, te_end)

        if len(te_pack.X) < 10:
            continue

        model, best_va, _, used_dev = _train_single_model(tr_pack, va_pack, fold_cfg, device)
        te_metrics = _evaluate_horizon_metrics(model, te_pack, scaler, used_dev)
        folds_out.append(
            {
                "fold": f_idx + 1,
                "train_samples": int(len(tr_pack.X)),
                "val_samples": int(len(va_pack.X)),
                "test_samples": int(len(te_pack.X)),
                "best_val_loss": round(best_va, 6),
                "test_metrics": te_metrics,
            }
        )
        for h in HORIZON_KEYS:
            if h in te_metrics:
                agg_collect[h]["mae"].append(te_metrics[h]["mae"])
                agg_collect[h]["rmse"].append(te_metrics[h]["rmse"])
                agg_collect[h]["directional_accuracy"].append(te_metrics[h]["directional_accuracy"])

    aggregate = {}
    for h in HORIZON_KEYS:
        if agg_collect[h]["mae"]:
            aggregate[h] = {
                "mae": round(float(np.mean(agg_collect[h]["mae"])), 4),
                "rmse": round(float(np.mean(agg_collect[h]["rmse"])), 4),
                "directional_accuracy": round(float(np.mean(agg_collect[h]["directional_accuracy"])), 2),
            }

    return {"n_folds": len(folds_out), "folds": folds_out, "aggregate": aggregate}


def train_multi_horizon_model(
    raw_1m_df: pd.DataFrame,
    cfg: MultiHorizonTrainingConfig,
    tracker: Optional[MultiHorizonStatusTracker] = None,
) -> Dict[str, Any]:
    """Full end-to-end training & artifact persistence for the 1m multi-horizon Transformer-LSTM."""
    set_reproducible_seed(cfg.seed)
    device = get_device()
    t0 = time.time()

    if tracker:
        tracker.update(
            is_training=True,
            status="preprocessing",
            symbol=cfg.symbol.upper(),
            epoch=0,
            total_epochs=cfg.epochs,
            progress_pct=5.0,
            history=[],
            error=None,
            device=str(device),
            message=f"Engineering 16 features & 60-candle 1m sequences for {cfg.symbol}...",
        )

    splits = prepare_multi_horizon_splits(raw_1m_df, seq_len=cfg.seq_len)
    scaler: MultiHorizonFeatureScaler = splits["scaler"]

    if tracker:
        tracker.update(
            status="training",
            message=f"Training {MODEL_DISPLAY_NAME} on {device} ({len(splits['train_pack'].X)} train sequences)...",
        )

    live_hist: List[Dict[str, float]] = []

    def on_epoch(ep: int, tr_loss: float, va_loss: float, best_va: float) -> None:
        live_hist.append({"epoch": ep, "train_loss": round(tr_loss, 6), "val_loss": round(va_loss, 6)})
        if tracker:
            tracker.update(
                epoch=ep,
                progress_pct=round(10.0 + 75.0 * (ep / max(1, cfg.epochs)), 1),
                training_loss=round(tr_loss, 6),
                validation_loss=round(va_loss, 6),
                best_val_loss=round(best_va, 6),
                history=list(live_hist),
                message=f"Epoch {ep}/{cfg.epochs} | train={tr_loss:.5f} | val={va_loss:.5f}",
            )

    model, best_val_loss, history, used_device = _train_single_model(
        splits["train_pack"], splits["val_pack"], cfg, device, on_epoch=on_epoch
    )

    val_metrics = _evaluate_horizon_metrics(model, splits["val_pack"], scaler, used_device)
    test_metrics = _evaluate_horizon_metrics(model, splits["test_pack"], scaler, used_device)

    wf_result = None
    if cfg.run_walk_forward:
        if tracker:
            tracker.update(status="walk_forward", progress_pct=88.0, message="Running chronological walk-forward validation...")
        wf_result = run_multi_horizon_walk_forward(raw_1m_df, cfg, used_device)

    # Save artifacts in backend/saved_models/multi_horizon/<SYMBOL>/
    art_dir = get_artifact_dir(cfg.symbol)
    weights_path = art_dir / "model_weights.pt"
    scaler_path = art_dir / "feature_scaler.pkl"
    config_path = art_dir / "config.json"

    torch.save(model.state_dict(), weights_path)
    with open(scaler_path, "wb") as sf:
        pickle.dump(scaler, sf)

    trained_at = datetime.now(timezone.utc).isoformat()
    elapsed = round(time.time() - t0, 2)
    param_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    config_payload = {
        "symbol": cfg.symbol.upper(),
        "model_name": MODEL_DISPLAY_NAME,
        "model_version": MODEL_VERSION,
        "data_timeframe": "1m",
        "horizons_minutes": [5, 15, 30],
        "seq_len": cfg.seq_len,
        "input_dim": len(splits["feature_names"]),
        "feature_names": splits["feature_names"],
        "architecture": {
            "d_model": cfg.d_model,
            "num_heads": cfg.num_heads,
            "num_encoder_layers": cfg.num_encoder_layers,
            "lstm_hidden_size": cfg.lstm_hidden_size,
            "lstm_layers": 2,
            "dropout": cfg.dropout,
            "parameter_count": param_count,
        },
        "training": {
            "epochs_configured": cfg.epochs,
            "epochs_trained": len(history),
            "batch_size": cfg.batch_size,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "huber_delta": cfg.huber_delta,
            "weights": {"w5": cfg.w5, "w15": cfg.w15, "w30": cfg.w30},
            "best_val_loss": round(best_val_loss, 6),
            "final_train_loss": history[-1]["train_loss"] if history else None,
            "final_val_loss": history[-1]["val_loss"] if history else None,
            "training_seconds": elapsed,
            "device": str(used_device),
            "trained_at": trained_at,
            "train_sequences": int(len(splits["train_pack"].X)),
            "val_sequences": int(len(splits["val_pack"].X)),
            "test_sequences": int(len(splits["test_pack"].X)),
            "clean_report": splits["clean_report"],
        },
        "metrics": {
            "validation": val_metrics,
            "test": test_metrics,
            "walk_forward": wf_result,
        },
        "history": history,
        "artifacts": {
            "weights_path": str(weights_path),
            "scaler_path": str(scaler_path),
            "config_path": str(config_path),
        },
    }

    with open(config_path, "w", encoding="utf-8") as cf:
        json.dump(config_payload, cf, indent=2)

    if tracker:
        tracker.update(
            is_training=False,
            status="ready",
            progress_pct=100.0,
            last_trained_at=trained_at,
            best_val_loss=round(best_val_loss, 6),
            device=str(used_device),
            history=history,
            message=(
                f"Trained {MODEL_DISPLAY_NAME} ({cfg.symbol} 1m) in {elapsed}s | "
                f"Test DA 5m={test_metrics.get('5m', {}).get('directional_accuracy', 0)}% / "
                f"15m={test_metrics.get('15m', {}).get('directional_accuracy', 0)}% / "
                f"30m={test_metrics.get('30m', {}).get('directional_accuracy', 0)}%"
            ),
        )

    return config_payload
