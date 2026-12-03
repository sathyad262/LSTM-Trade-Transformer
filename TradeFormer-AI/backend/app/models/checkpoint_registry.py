"""
Atomic Checkpoint Manager & Strict Model Registry for all 72 Configurations
(6 Architectures × 3 Assets × 4 Market Timeframes).

Directory convention:
  models/registry/{ASSET}/{TIMEFRAME}/{ASSET}_{ARCH}_{TF}_v{N}/
    - weights.pt
    - feature_scaler.pkl
    - metadata.json

Enforces:
  - Atomic saves (write .tmp -> SHA-256 -> os.replace)
  - Full integrity verification (file check + SHA-256 + weights reload + scaler check + forward pass + latency)
  - Strict exact-match lookup on (asset, architecture, timeframe) — NEVER falls back across assets/timeframes/models
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from app.config import MODELS_REGISTRY_DIR, get_device
from app.features.automated_features import AutomatedScalerBundle
from app.models.factory import MODEL_CATALOG, count_parameters, create_model


ARCH_SHORT_CODE: Dict[str, str] = {
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "TRANSFORMER",
    "hybrid_lstm": "TRANSFORMER_LSTM",
    "hybrid_gru": "TRANSFORMER_GRU",
    "hybrid_three_stream": "THREE_STREAM",
}


class AutomatedMultiHorizonModel(nn.Module):
    """
    Reuses any of the 6 existing PyTorch architectures (Models A–F) as the shared backbone
    and attaches a 3-output multi-horizon head predicting (5m, 15m, 30m) cumulative log returns
    alongside the existing multi-task outputs (price_return, regime_logits, vol_logits, vol_cont, risk_score).
    """

    def __init__(
        self,
        model_key: str,
        input_dim: int,
        d_model: int = 32,
        num_heads: int = 4,
        hidden_size: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.model_key = model_key
        self.backbone = create_model(
            model_key=model_key,
            input_dim=input_dim,
            d_model=d_model,
            num_heads=num_heads,
            hidden_size=hidden_size,
            dropout=dropout,
        )
        # Hook the shared representation feeding the existing multi-task heads (dimension = d_model)
        self._last_hidden: Optional[torch.Tensor] = None
        self.backbone.heads.shared_norm.register_forward_hook(self._capture_hidden)

        self.horizon_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),  # [5m, 15m, 30m] cumulative log returns
        )

    def _capture_hidden(self, _module, _inputs, output):
        self._last_hidden = output

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.backbone(x)
        if self._last_hidden is None:
            raise RuntimeError("Failed to capture shared backbone hidden state for multi-horizon head.")
        out["horizon_returns"] = self.horizon_head(self._last_hidden)  # [B, 3]
        return out


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_checkpoint_id(symbol: str, model_key: str, timeframe: str, version_num: int) -> str:
    arch = ARCH_SHORT_CODE.get(model_key.lower(), model_key.upper())
    return f"{symbol.upper()}_{arch}_{timeframe.upper()}_v{version_num}"


class CheckpointRegistry:
    """Manages atomic checkpoint persistence, SHA-256 verification, and strict exact-match loading."""

    def __init__(self, base_dir: Path = MODELS_REGISTRY_DIR):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _slot_dir(self, symbol: str, timeframe: str) -> Path:
        d = self.base_dir / symbol.upper() / timeframe.lower()
        d.mkdir(parents=True, exist_ok=True)
        return d

    def next_version_number(self, symbol: str, model_key: str, timeframe: str) -> int:
        slot = self._slot_dir(symbol, timeframe)
        arch = ARCH_SHORT_CODE.get(model_key.lower(), model_key.upper())
        prefix = f"{symbol.upper()}_{arch}_{timeframe.upper()}_v"
        existing = []
        for p in slot.iterdir():
            if p.is_dir() and p.name.startswith(prefix):
                try:
                    existing.append(int(p.name[len(prefix):]))
                except ValueError:
                    pass
        return max(existing, default=0) + 1

    def save_checkpoint_atomic(
        self,
        model: AutomatedMultiHorizonModel,
        scaler_bundle: AutomatedScalerBundle,
        symbol: str,
        model_key: str,
        timeframe: str,
        model_config: Dict[str, Any],
        seq_len: int,
        dataset_version: str,
        training_date_start: str,
        training_date_end: str,
        val_metrics: Dict[str, Any],
        test_metrics: Dict[str, Any],
        horizon_metrics: Dict[str, Any],
        device_used: str,
        training_seconds: float,
    ) -> Dict[str, Any]:
        """Atomically persist weights, fitted scalers, and full metadata, then verify integrity."""
        version_num = self.next_version_number(symbol, model_key, timeframe)
        ckpt_id = build_checkpoint_id(symbol, model_key, timeframe, version_num)
        ckpt_dir = self._slot_dir(symbol, timeframe) / ckpt_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        weights_path = ckpt_dir / "weights.pt"
        scaler_path = ckpt_dir / "feature_scaler.pkl"
        meta_path = ckpt_dir / "metadata.json"

        # 1. Atomic weights write
        tmp_w = ckpt_dir / "weights.pt.tmp"
        torch.save(model.state_dict(), tmp_w)
        os.replace(tmp_w, weights_path)
        sha256_w = compute_file_sha256(weights_path)

        # 2. Atomic scaler write
        tmp_s = ckpt_dir / "feature_scaler.pkl.tmp"
        with open(tmp_s, "wb") as sf:
            pickle.dump(scaler_bundle, sf)
        os.replace(tmp_s, scaler_path)
        sha256_s = compute_file_sha256(scaler_path)

        trained_at = datetime.now(timezone.utc).isoformat()
        metadata = {
            "checkpoint_id": ckpt_id,
            "version": f"v{version_num}",
            "version_num": version_num,
            "asset": symbol.upper(),
            "model_key": model_key.lower(),
            "architecture": MODEL_CATALOG[model_key.lower()]["name"],
            "market_timeframe": timeframe.lower(),
            "model_config": model_config,
            "feature_names": list(scaler_bundle.feature_names),
            "input_dim": len(scaler_bundle.feature_names),
            "sequence_length": int(seq_len),
            "forecast_horizons": [5, 15, 30],
            "dataset_version": dataset_version,
            "training_date_range": {"start": training_date_start, "end": training_date_end},
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "horizon_metrics": horizon_metrics,
            "parameter_count": count_parameters(model),
            "device": device_used,
            "training_seconds": training_seconds,
            "training_timestamp": trained_at,
            "sha256_weights": sha256_w,
            "sha256_scaler": sha256_s,
            "checkpoint_dir": str(ckpt_dir),
            "weights_path": str(weights_path),
            "scaler_path": str(scaler_path),
            "metadata_path": str(meta_path),
        }

        # 3. Atomic metadata write
        tmp_m = ckpt_dir / "metadata.json.tmp"
        with open(tmp_m, "w", encoding="utf-8") as mf:
            json.dump(metadata, mf, indent=2)
        os.replace(tmp_m, meta_path)

        # 4. Immediate reload & integrity verification before returning READY
        verification = self.verify_checkpoint_dir(ckpt_dir)
        if not verification["verified"]:
            raise RuntimeError(f"Saved checkpoint {ckpt_id} failed integrity check: {verification['error']}")

        metadata["inference_latency_ms"] = verification["inference_latency_ms"]
        with open(tmp_m, "w", encoding="utf-8") as mf:
            json.dump(metadata, mf, indent=2)
        os.replace(tmp_m, meta_path)

        return metadata

    def verify_checkpoint_dir(self, ckpt_dir: Path | str) -> Dict[str, Any]:
        """Verify SHA-256 hashes, reload weights + scalers, verify feature schema, and run a real forward pass."""
        ckpt_dir = Path(ckpt_dir)
        weights_path = ckpt_dir / "weights.pt"
        scaler_path = ckpt_dir / "feature_scaler.pkl"
        meta_path = ckpt_dir / "metadata.json"

        for p in (weights_path, scaler_path, meta_path):
            if not p.exists() or p.stat().st_size == 0:
                return {"verified": False, "error": f"Missing or empty artifact: {p.name}"}

        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)

            if compute_file_sha256(weights_path) != meta.get("sha256_weights"):
                return {"verified": False, "error": "Weights SHA-256 checksum mismatch (corrupted file)"}
            if compute_file_sha256(scaler_path) != meta.get("sha256_scaler"):
                return {"verified": False, "error": "Scaler SHA-256 checksum mismatch (corrupted file)"}

            with open(scaler_path, "rb") as sf:
                scaler: AutomatedScalerBundle = pickle.load(sf)

            if not getattr(scaler, "is_fitted", False):
                return {"verified": False, "error": "Scaler is not fitted"}
            if list(scaler.feature_names) != list(meta["feature_names"]):
                return {"verified": False, "error": "Feature name/order mismatch between scaler and metadata"}

            mc = meta["model_config"]
            device = get_device()
            model = AutomatedMultiHorizonModel(
                model_key=meta["model_key"],
                input_dim=int(meta["input_dim"]),
                d_model=int(mc["d_model"]),
                num_heads=int(mc["num_heads"]),
                hidden_size=int(mc["hidden_size"]),
                dropout=float(mc["dropout"]),
            )
            state_dict = torch.load(weights_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()

            dummy = torch.zeros(1, int(meta["sequence_length"]), int(meta["input_dim"]), device=device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model(dummy)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if out["horizon_returns"].shape != (1, 3):
                return {"verified": False, "error": f"Invalid horizon_returns shape: {tuple(out['horizon_returns'].shape)}"}
            if not torch.isfinite(out["price_return"]).all() or not torch.isfinite(out["horizon_returns"]).all():
                return {"verified": False, "error": "Non-finite outputs detected during verification forward pass"}

            return {
                "verified": True,
                "checkpoint_id": meta["checkpoint_id"],
                "model_key": meta["model_key"],
                "asset": meta["asset"],
                "timeframe": meta["market_timeframe"],
                "parameter_count": count_parameters(model),
                "inference_latency_ms": latency_ms,
                "device": str(device),
                "error": None,
            }
        except Exception as exc:
            return {"verified": False, "error": str(exc)}

    def load_verified_bundle(
        self, ckpt_dir: Path | str
    ) -> Tuple[AutomatedMultiHorizonModel, AutomatedScalerBundle, Dict[str, Any], torch.device]:
        """Load and integrity-check an exact checkpoint directory for live inference."""
        ckpt_dir = Path(ckpt_dir)
        check = self.verify_checkpoint_dir(ckpt_dir)
        if not check["verified"]:
            raise RuntimeError(f"Checkpoint integrity verification failed: {check['error']}")

        with open(ckpt_dir / "metadata.json", "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        with open(ckpt_dir / "feature_scaler.pkl", "rb") as sf:
            scaler: AutomatedScalerBundle = pickle.load(sf)

        mc = meta["model_config"]
        device = get_device()
        model = AutomatedMultiHorizonModel(
            model_key=meta["model_key"],
            input_dim=int(meta["input_dim"]),
            d_model=int(mc["d_model"]),
            num_heads=int(mc["num_heads"]),
            hidden_size=int(mc["hidden_size"]),
            dropout=float(mc["dropout"]),
        )
        state_dict = torch.load(ckpt_dir / "weights.pt", map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model, scaler, meta, device
