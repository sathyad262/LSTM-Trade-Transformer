"""
Model training engine with early stopping, LR scheduling, gradient clipping,
reproducible seeds, live training status, hardware telemetry, optional Optuna HPO,
and full checkpoint + scaler persistence.
"""

from __future__ import annotations

import copy
import pickle
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset

from app.config import RANDOM_SEED, SAVED_MODELS_DIR, get_device
from app.features.indicators import MODEL_FEATURE_COLUMNS, compute_all_indicators, get_valid_model_dataframe
from app.features.selector import select_features_xgboost_shap
from app.losses.dva_loss import MultiTaskDVALoss
from app.models.factory import MODEL_CATALOG, count_parameters, create_model
from app.preprocessing.pipeline import (
    FeatureScalerSuite,
    SequenceDatasetPack,
    build_sliding_windows,
    chronological_split_indices,
    clean_ohlcv_dataframe,
    compute_pacf_lookback,
)
from app.training.targets import build_multitask_targets


def set_reproducible_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_hardware_telemetry() -> Dict[str, Any]:
    device = get_device()
    vm = psutil.virtual_memory()
    info: Dict[str, Any] = {
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0,
        "cpu_percent": float(psutil.cpu_percent(interval=None)),
        "ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "ram_percent": float(vm.percent),
    }
    return info


@dataclass
class TrainingConfig:
    symbol: str = "BTCUSDT"
    timeframe: str = "1h"
    model_key: str = "hybrid_lstm"
    d_model: int = 32
    num_heads: int = 4
    hidden_size: int = 16
    dropout: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 32
    epochs: int = 50
    patience: int = 10
    lookback: int = 60
    use_pacf_lookback: bool = True
    scaler_mode: str = "hybrid"
    huber_delta: float = 1.0
    lambda_base: float = 0.1
    lambda_max: float = 1.5
    alpha: float = 1.0
    beta: float = 0.45
    gamma: float = 0.30
    eta: float = 0.25
    run_walk_forward: bool = False
    use_optuna: bool = False
    optuna_trials: int = 4
    seed: int = RANDOM_SEED


class TrainingStatusTracker:
    """Thread-safe live status for frontend polling during background training."""

    def __init__(self):
        self._lock = threading.RLock()
        self._state: Dict[str, Any] = {
            "is_training": False,
            "status": "idle",
            "model_key": None,
            "symbol": None,
            "timeframe": None,
            "current_epoch": 0,
            "total_epochs": 0,
            "progress_pct": 0.0,
            "train_loss": None,
            "val_loss": None,
            "best_val_loss": None,
            "best_checkpoint": None,
            "history": [],
            "hardware": get_hardware_telemetry(),
            "message": "Ready to train",
            "error": None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)
            self._state["hardware"] = get_hardware_telemetry()
            self._state["updated_at"] = datetime.now(timezone.utc).isoformat()

    def get(self) -> Dict[str, Any]:
        with self._lock:
            snapshot = copy.deepcopy(self._state)
            snapshot["hardware"] = get_hardware_telemetry()
            return snapshot


def _make_loader(pack: SequenceDatasetPack, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.tensor(pack.X, dtype=torch.float32),
        torch.tensor(pack.y_return, dtype=torch.float32),
        torch.tensor(pack.y_regime, dtype=torch.long),
        torch.tensor(pack.y_vol_class, dtype=torch.long),
        torch.tensor(pack.y_vol_cont, dtype=torch.float32),
        torch.tensor(pack.y_risk, dtype=torch.float32),
        torch.tensor(pack.vol_proxy, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate_predictions_metrics(
    model: torch.nn.Module,
    pack: SequenceDatasetPack,
    scaler_suite: FeatureScalerSuite,
    prices: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute genuine regression + classification metrics on an out-of-sample split."""
    if len(pack.X) == 0:
        return {}, {}

    model.eval()
    all_ret_sc, all_reg_logits, all_vol_logits, all_vol_cont, all_risk = [], [], [], [], []
    loader = _make_loader(pack, batch_size=64, shuffle=False)

    with torch.no_grad():
        for xb, *_ in loader:
            out = model(xb.to(device))
            all_ret_sc.append(out["price_return"].cpu().numpy())
            all_reg_logits.append(out["regime_logits"].cpu().numpy())
            all_vol_logits.append(out["vol_logits"].cpu().numpy())
            all_vol_cont.append(out["vol_cont"].cpu().numpy())
            all_risk.append(out["risk_score"].cpu().numpy())

    pred_ret_sc = np.concatenate(all_ret_sc)
    pred_log_ret = scaler_suite.inverse_transform_target(pred_ret_sc)
    actual_log_ret = scaler_suite.inverse_transform_target(pack.y_return)

    p_curr = prices[pack.end_indices]
    pred_price = p_curr * np.exp(np.clip(pred_log_ret, -0.35, 0.35))
    actual_price = p_curr * np.exp(actual_log_ret)

    mae = float(mean_absolute_error(actual_price, pred_price))
    rmse = float(np.sqrt(mean_squared_error(actual_price, pred_price)))
    mape = float(np.mean(np.abs((actual_price - pred_price) / np.where(actual_price == 0, 1e-8, actual_price))) * 100.0)
    r2_price = float(r2_score(actual_price, pred_price)) if len(actual_price) > 2 else 0.0
    r2_ret = float(r2_score(actual_log_ret, pred_log_ret)) if len(actual_log_ret) > 2 else 0.0
    mda = float(np.mean(np.sign(pred_log_ret) == np.sign(actual_log_ret)) * 100.0)

    reg_logits = np.concatenate(all_reg_logits)
    reg_probs = torch.softmax(torch.tensor(reg_logits), dim=-1).numpy()
    pred_regime = np.argmax(reg_probs, axis=-1)
    actual_regime = pack.y_regime

    acc = float(accuracy_score(actual_regime, pred_regime) * 100.0)
    prec = float(precision_score(actual_regime, pred_regime, average="macro", zero_division=0) * 100.0)
    rec = float(recall_score(actual_regime, pred_regime, average="macro", zero_division=0) * 100.0)
    f1 = float(f1_score(actual_regime, pred_regime, average="macro", zero_division=0) * 100.0)
    cm = confusion_matrix(actual_regime, pred_regime, labels=[0, 1, 2]).tolist()

    vol_logits = np.concatenate(all_vol_logits)
    pred_vol_cls = np.argmax(vol_logits, axis=-1)
    vol_acc = float(accuracy_score(pack.y_vol_class, pred_vol_cls) * 100.0)

    metrics = {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
        "r2": round(r2_price, 5),
        "r2_return": round(r2_ret, 5),
        "mda": round(mda, 2),
        "regime_accuracy": round(acc, 2),
        "regime_precision": round(prec, 2),
        "regime_recall": round(rec, 2),
        "regime_f1": round(f1, 2),
        "confusion_matrix": cm,
        "volatility_accuracy": round(vol_acc, 2),
        "n_samples": int(len(actual_price)),
    }
    arrays = {
        "pred_price": pred_price,
        "actual_price": actual_price,
        "pred_log_ret": pred_log_ret,
        "actual_log_ret": actual_log_ret,
        "regime_probs": reg_probs,
        "pred_regime": pred_regime,
        "pred_vol_cont": np.concatenate(all_vol_cont),
        "pred_risk": np.concatenate(all_risk) * 100.0,
        "end_indices": pack.end_indices,
    }
    return metrics, arrays


def _fit_torch_model(
    model: torch.nn.Module,
    train_pack: SequenceDatasetPack,
    val_pack: SequenceDatasetPack,
    cfg: TrainingConfig,
    device: torch.device,
    status_cb: Optional[Callable[[int, float, float, float], None]] = None,
) -> Tuple[torch.nn.Module, float, List[Dict[str, float]]]:
    model = model.to(device)
    criterion = MultiTaskDVALoss(
        alpha=cfg.alpha,
        beta=cfg.beta,
        gamma=cfg.gamma,
        eta=cfg.eta,
        huber_delta=cfg.huber_delta,
        lambda_base=cfg.lambda_base,
        lambda_max=cfg.lambda_max,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    train_loader = _make_loader(train_pack, batch_size=cfg.batch_size, shuffle=True)
    val_loader = _make_loader(val_pack, batch_size=64, shuffle=False)

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    wait = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_losses = []
        for xb, yr, yreg, yvc, yvcont, yrisk, vp in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(xb.to(device))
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        train_loss = float(np.mean(tr_losses)) if tr_losses else 0.0

        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb, yr, yreg, yvc, yvcont, yrisk, vp in val_loader:
                out = model(xb.to(device))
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

        val_loss = float(np.mean(va_losses)) if va_losses else train_loss
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if status_cb:
            status_cb(epoch, train_loss, val_loss, best_val_loss)

        if wait >= cfg.patience:
            break

    model.load_state_dict(best_weights)
    return model, best_val_loss, history


def prepare_training_pipeline_data(
    raw_df: pd.DataFrame,
    cfg: TrainingConfig,
) -> Dict[str, Any]:
    """Full leak-free preprocessing -> indicators -> chronological split -> SHAP -> PACF -> scaling -> windows."""
    cleaned_df, clean_report = clean_ohlcv_dataframe(raw_df)
    ind_df = compute_all_indicators(cleaned_df)
    valid_df = get_valid_model_dataframe(ind_df)

    if len(valid_df) < 180:
        raise ValueError(f"Insufficient cleaned rows after indicators ({len(valid_df)}). Need at least 180 candles.")

    train_end, val_end = chronological_split_indices(len(valid_df) - 1, train_ratio=0.70, val_ratio=0.15)
    target_df, target_meta = build_multitask_targets(valid_df, train_end_idx=train_end)

    # Recompute split boundaries on target_df
    train_end, val_end = chronological_split_indices(len(target_df), train_ratio=0.70, val_ratio=0.15)

    # Fit XGBoost + SHAP strictly on training rows
    candidate_cols = [c for c in MODEL_FEATURE_COLUMNS if c in target_df.columns]
    shap_result = select_features_xgboost_shap(
        target_df.iloc[:train_end][candidate_cols],
        target_df.iloc[:train_end]["target_next_log_return"].values,
        random_state=cfg.seed,
    )
    selected_features = shap_result["selected_features"]

    # Adaptive PACF lookback computed strictly on training log returns
    pacf_info = compute_pacf_lookback(
        target_df.iloc[:train_end]["log_return"].values,
        min_lookback=16,
        max_lookback=min(90, max(24, train_end // 5)),
        default_lookback=cfg.lookback,
    )
    chosen_lookback = pacf_info["lookback"] if cfg.use_pacf_lookback else cfg.lookback
    chosen_lookback = int(min(chosen_lookback, max(12, train_end - 30)))
    lookback_mode = pacf_info["method"] if cfg.use_pacf_lookback else "fixed"

    # Fit scalers strictly on training rows
    X_all = target_df[selected_features].values.astype(np.float64)
    y_ret_all = target_df["target_next_log_return"].values.astype(np.float64)

    scaler_suite = FeatureScalerSuite(mode=cfg.scaler_mode)
    scaler_suite.fit(X_all[:train_end], y_ret_all[:train_end], selected_features)

    X_scaled = scaler_suite.transform_X(X_all)
    y_ret_scaled = scaler_suite.transform_target(y_ret_all)
    y_regime = target_df["target_regime"].values.astype(np.int64)
    y_vol_class = target_df["target_vol_class"].values.astype(np.int64)
    y_vol_cont = target_df["target_vol_cont"].values.astype(np.float32)
    y_risk = target_df["target_risk_01"].values.astype(np.float32)
    vol_proxy = target_df["vol_proxy_norm"].values.astype(np.float32)

    train_pack = build_sliding_windows(
        X_scaled, y_ret_scaled, y_regime, y_vol_class, y_vol_cont, y_risk, vol_proxy,
        lookback=chosen_lookback, start_idx=0, end_idx=train_end,
    )
    val_pack = build_sliding_windows(
        X_scaled, y_ret_scaled, y_regime, y_vol_class, y_vol_cont, y_risk, vol_proxy,
        lookback=chosen_lookback, start_idx=train_end, end_idx=val_end,
    )
    test_pack = build_sliding_windows(
        X_scaled, y_ret_scaled, y_regime, y_vol_class, y_vol_cont, y_risk, vol_proxy,
        lookback=chosen_lookback, start_idx=val_end, end_idx=len(target_df),
    )

    return {
        "clean_report": clean_report,
        "target_df": target_df,
        "target_meta": target_meta,
        "shap_result": shap_result,
        "selected_features": selected_features,
        "pacf_info": pacf_info,
        "lookback": chosen_lookback,
        "lookback_mode": lookback_mode,
        "scaler_suite": scaler_suite,
        "train_pack": train_pack,
        "val_pack": val_pack,
        "test_pack": test_pack,
        "train_end": train_end,
        "val_end": val_end,
    }


def train_and_evaluate_model(
    raw_df: pd.DataFrame,
    cfg: TrainingConfig,
    tracker: Optional[TrainingStatusTracker] = None,
) -> Dict[str, Any]:
    """End-to-end training pipeline producing saved model bundle + real train/val/test metrics."""
    set_reproducible_seed(cfg.seed)
    device = get_device()
    t_start = time.time()

    if tracker:
        tracker.update(
            is_training=True,
            status="preprocessing",
            model_key=cfg.model_key,
            symbol=cfg.symbol,
            timeframe=cfg.timeframe,
            current_epoch=0,
            total_epochs=cfg.epochs,
            progress_pct=5.0,
            history=[],
            error=None,
            message=f"Preprocessing {cfg.symbol} ({cfg.timeframe}) + XGBoost/SHAP + PACF...",
        )

    prep = prepare_training_pipeline_data(raw_df, cfg)
    input_dim = len(prep["selected_features"])

    # Optional lightweight Optuna hyperparameter optimization
    best_lr = cfg.learning_rate
    best_dropout = cfg.dropout
    if cfg.use_optuna:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial: "optuna.Trial") -> float:
            trial_cfg = copy.deepcopy(cfg)
            trial_cfg.learning_rate = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
            trial_cfg.dropout = trial.suggest_float("dropout", 0.1, 0.35)
            trial_cfg.epochs = min(12, cfg.epochs)
            trial_cfg.patience = 4
            m = create_model(
                cfg.model_key, input_dim=input_dim, d_model=cfg.d_model,
                num_heads=cfg.num_heads, hidden_size=cfg.hidden_size, dropout=trial_cfg.dropout,
            )
            _, val_loss, _ = _fit_torch_model(m, prep["train_pack"], prep["val_pack"], trial_cfg, device)
            return val_loss

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=max(2, cfg.optuna_trials))
        best_lr = float(study.best_params["lr"])
        best_dropout = float(study.best_params["dropout"])
        cfg = copy.deepcopy(cfg)
        cfg.learning_rate = best_lr
        cfg.dropout = best_dropout

    model = create_model(
        cfg.model_key,
        input_dim=input_dim,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        hidden_size=cfg.hidden_size,
        dropout=cfg.dropout,
    )

    if tracker:
        tracker.update(status="training", message=f"Training {MODEL_CATALOG[cfg.model_key]['name']} on {device}...")

    live_history: List[Dict[str, float]] = []

    def on_epoch(ep: int, tr_loss: float, va_loss: float, best_va: float) -> None:
        live_history.append({"epoch": ep, "train_loss": round(tr_loss, 5), "val_loss": round(va_loss, 5)})
        if tracker:
            tracker.update(
                current_epoch=ep,
                progress_pct=round(10.0 + 80.0 * (ep / max(1, cfg.epochs)), 1),
                train_loss=round(tr_loss, 5),
                val_loss=round(va_loss, 5),
                best_val_loss=round(best_va, 5),
                history=list(live_history),
                message=f"Epoch {ep}/{cfg.epochs} | train={tr_loss:.4f} | val={va_loss:.4f}",
            )

    model, best_val_loss, history = _fit_torch_model(
        model, prep["train_pack"], prep["val_pack"], cfg, device, status_cb=on_epoch
    )

    prices = prep["target_df"]["close"].values
    train_metrics, _ = evaluate_predictions_metrics(model, prep["train_pack"], prep["scaler_suite"], prices, device)
    val_metrics, _ = evaluate_predictions_metrics(model, prep["val_pack"], prep["scaler_suite"], prices, device)
    test_metrics, test_arrays = evaluate_predictions_metrics(model, prep["test_pack"], prep["scaler_suite"], prices, device)

    # Save checkpoint + scalers + metadata bundle
    ckpt_name = f"{cfg.model_key}_{cfg.symbol}_{cfg.timeframe}.pt"
    ckpt_path = SAVED_MODELS_DIR / ckpt_name
    scaler_path = SAVED_MODELS_DIR / f"{cfg.model_key}_{cfg.symbol}_{cfg.timeframe}_scalers.pkl"

    with open(scaler_path, "wb") as sf:
        pickle.dump(prep["scaler_suite"], sf)

    checkpoint_payload = {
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
        "target_meta": prep["target_meta"],
        "scaler_path": str(scaler_path),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint_payload, ckpt_path)

    # Optional Walk-Forward validation summary
    wf_summary = None
    if cfg.run_walk_forward:
        from app.training.walk_forward import run_expanding_walk_forward
        if tracker:
            tracker.update(status="walk_forward", progress_pct=92.0, message="Running expanding walk-forward validation...")
        wf_summary = run_expanding_walk_forward(raw_df, cfg, n_folds=3)

    elapsed = round(time.time() - t_start, 2)
    metrics_bundle = {
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "pacf": prep["pacf_info"],
        "target_meta": prep["target_meta"],
        "clean_report": prep["clean_report"],
        "parameter_count": count_parameters(model),
        "device": str(device),
        "training_seconds": elapsed,
        "hyperparameters": {
            "d_model": cfg.d_model,
            "num_heads": cfg.num_heads,
            "hidden_size": cfg.hidden_size,
            "dropout": cfg.dropout,
            "learning_rate": cfg.learning_rate,
            "batch_size": cfg.batch_size,
            "lookback": prep["lookback"],
            "lookback_mode": prep["lookback_mode"],
            "optuna_used": cfg.use_optuna,
        },
    }

    if tracker:
        tracker.update(
            is_training=False,
            status="completed",
            progress_pct=100.0,
            best_val_loss=round(best_val_loss, 5),
            best_checkpoint=str(ckpt_path),
            history=history,
            message=f"Completed {MODEL_CATALOG[cfg.model_key]['name']} in {elapsed}s (Test MDA: {test_metrics.get('mda', 0):.2f}%)",
        )

    return {
        "model_key": cfg.model_key,
        "model_name": MODEL_CATALOG[cfg.model_key]["name"],
        "symbol": cfg.symbol,
        "timeframe": cfg.timeframe,
        "checkpoint_path": str(ckpt_path),
        "lookback": prep["lookback"],
        "lookback_mode": prep["lookback_mode"],
        "epochs_trained": len(history),
        "best_val_loss": round(best_val_loss, 5),
        "metrics": metrics_bundle,
        "history": history,
        "selected_features": prep["selected_features"],
        "shap_importance": prep["shap_result"]["rankings"],
        "walk_forward": wf_summary,
        "test_arrays": test_arrays,
    }
