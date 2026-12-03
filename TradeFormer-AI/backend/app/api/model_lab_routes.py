"""Dedicated FastAPI router strictly under /api/model-lab/ namespace."""

from __future__ import annotations

from typing import List, Literal, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app.api.schemas import ModelKeyLiteral, ScalerLiteral, SymbolLiteral, TimeframeLiteral
from app.services.model_lab_service import ModelLabService
from app.training.trainer import TrainingConfig


class _LabBase(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class ModelLabTrainRequest(_LabBase):
    symbol: SymbolLiteral = "BTCUSDT"
    timeframe: TimeframeLiteral = "1h"
    model_key: ModelKeyLiteral = "hybrid_lstm"
    experiment_name: Optional[str] = None
    d_model: int = Field(default=32, ge=16, le=64)
    num_heads: int = Field(default=4, ge=1, le=8)
    hidden_size: int = Field(default=16, ge=8, le=64)
    dropout: float = Field(default=0.2, ge=0.0, le=0.5)
    learning_rate: float = Field(default=0.001, gt=1e-5, le=0.05)
    weight_decay: float = Field(default=0.0001, ge=0.0, le=0.05)
    batch_size: int = Field(default=32, ge=8, le=64)
    epochs: int = Field(default=25, ge=3, le=100)
    patience: int = Field(default=8, ge=2, le=25)
    lookback: int = Field(default=60, ge=16, le=120)
    use_pacf_lookback: bool = True
    scaler_mode: ScalerLiteral = "hybrid"


class ModelLabBenchmarkRequest(_LabBase):
    symbol: SymbolLiteral = "BTCUSDT"
    timeframe: TimeframeLiteral = "1h"
    model_keys: List[ModelKeyLiteral] = Field(
        default_factory=lambda: ["lstm", "gru", "transformer", "hybrid_lstm", "hybrid_gru"]
    )
    epochs: int = Field(default=15, ge=3, le=60)
    batch_size: int = Field(default=32, ge=8, le=64)
    use_pacf_lookback: bool = True


class ModelLabAblationRequest(_LabBase):
    symbol: SymbolLiteral = "BTCUSDT"
    timeframe: TimeframeLiteral = "1h"
    epochs: int = Field(default=15, ge=3, le=60)
    batch_size: int = Field(default=32, ge=8, le=64)


class ModelLabWalkForwardRequest(_LabBase):
    symbol: SymbolLiteral = "BTCUSDT"
    timeframe: TimeframeLiteral = "1h"
    model_key: ModelKeyLiteral = "hybrid_lstm"
    n_folds: int = Field(default=3, ge=2, le=6)
    fold_epochs: int = Field(default=14, ge=3, le=40)


class StageUpdateRequest(_LabBase):
    stage: Literal["Staging", "Production", "Archived"]


class HistoricalDownloadRequest(_LabBase):
    symbols: List[SymbolLiteral] = Field(default_factory=lambda: ["BTCUSDT", "ETHUSDT", "BNBUSDT"])
    max_months: Optional[int] = Field(default=None, ge=1, le=180)
    resume: bool = True


class AutomatedTrainBatchRequest(_LabBase):
    symbols: List[SymbolLiteral] = Field(default_factory=lambda: ["BTCUSDT", "ETHUSDT", "BNBUSDT"])
    model_keys: List[ModelKeyLiteral] = Field(
        default_factory=lambda: ["lstm", "gru", "transformer", "hybrid_lstm", "hybrid_gru", "hybrid_three_stream"]
    )
    timeframes: List[TimeframeLiteral] = Field(default_factory=lambda: ["15m", "1h", "4h", "1d"])
    epochs: int = Field(default=25, ge=3, le=100)
    batch_size: int = Field(default=32, ge=16, le=64)
    seq_len: int = Field(default=60, ge=20, le=120)
    skip_already_ready: bool = False


def create_model_lab_router(lab_service: ModelLabService) -> APIRouter:
    router = APIRouter(prefix="/api/model-lab", tags=["Model Lab"])

    @router.get("/overview")
    def overview(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: TimeframeLiteral = Query(default="1h"),
    ):
        return lab_service.get_overview(symbol=symbol, timeframe=timeframe)

    @router.get("/architectures")
    def architectures():
        return {"models": lab_service.lab_db.list_registered_models()}

    @router.post("/train")
    def train(req: ModelLabTrainRequest):
        cfg = TrainingConfig(
            symbol=req.symbol,
            timeframe=req.timeframe,
            model_key=req.model_key,
            d_model=req.d_model,
            num_heads=req.num_heads,
            hidden_size=req.hidden_size,
            dropout=req.dropout,
            learning_rate=req.learning_rate,
            weight_decay=req.weight_decay,
            batch_size=req.batch_size,
            epochs=req.epochs,
            patience=req.patience,
            lookback=req.lookback,
            use_pacf_lookback=req.use_pacf_lookback,
            scaler_mode=req.scaler_mode,
        )
        try:
            return lab_service.start_training(cfg, experiment_name=req.experiment_name, blocking=False)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/training/monitor")
    def training_monitor():
        return lab_service.monitor.get()

    @router.get("/benchmark")
    def benchmark(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: TimeframeLiteral = Query(default="1h"),
    ):
        return lab_service.get_benchmark_leaderboard(symbol=symbol, timeframe=timeframe)

    @router.post("/benchmark/run")
    def benchmark_run(req: ModelLabBenchmarkRequest):
        try:
            return lab_service.start_benchmark(
                symbol=req.symbol,
                timeframe=req.timeframe,
                model_keys=list(req.model_keys),
                epochs=req.epochs,
                batch_size=req.batch_size,
                use_pacf_lookback=req.use_pacf_lookback,
                blocking=False,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/ablation")
    def ablation_list(
        symbol: Optional[SymbolLiteral] = Query(default=None),
        timeframe: Optional[TimeframeLiteral] = Query(default=None),
    ):
        return {"results": lab_service.lab_db.list_ablation_results(symbol=symbol, timeframe=timeframe)}

    @router.post("/ablation/run")
    def ablation_run(req: ModelLabAblationRequest):
        try:
            return lab_service.start_ablation(
                symbol=req.symbol,
                timeframe=req.timeframe,
                epochs=req.epochs,
                batch_size=req.batch_size,
                blocking=False,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/walk-forward")
    def walk_forward_list(
        symbol: Optional[SymbolLiteral] = Query(default=None),
        timeframe: Optional[TimeframeLiteral] = Query(default=None),
    ):
        return {"results": lab_service.lab_db.list_walk_forward_results(symbol=symbol, timeframe=timeframe)}

    @router.post("/walk-forward/run")
    def walk_forward_run(req: ModelLabWalkForwardRequest):
        try:
            return lab_service.start_walk_forward(
                symbol=req.symbol,
                timeframe=req.timeframe,
                model_key=req.model_key,
                n_folds=req.n_folds,
                fold_epochs=req.fold_epochs,
                blocking=False,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/explainability")
    def explainability(
        symbol: SymbolLiteral = Query(default="BTCUSDT"),
        timeframe: TimeframeLiteral = Query(default="1h"),
        model_key: ModelKeyLiteral = Query(default="hybrid_lstm"),
    ):
        try:
            return lab_service.get_explainability(symbol=symbol, timeframe=timeframe, model_key=model_key)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/experiments")
    def experiments_list(
        symbol: Optional[SymbolLiteral] = Query(default=None),
        timeframe: Optional[TimeframeLiteral] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ):
        return {"experiments": lab_service.lab_db.list_experiments(symbol=symbol, timeframe=timeframe, limit=limit)}

    @router.get("/experiments/{experiment_id}")
    def experiment_detail(experiment_id: int):
        detail = lab_service.lab_db.get_experiment_detail(experiment_id)
        if not detail:
            raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found.")
        return detail

    @router.get("/registry")
    def registry_list(
        symbol: Optional[SymbolLiteral] = Query(default=None),
        timeframe: Optional[TimeframeLiteral] = Query(default=None),
    ):
        return {"versions": lab_service.lab_db.list_model_versions(symbol=symbol, timeframe=timeframe)}

    @router.post("/registry/{version_id}/stage")
    def registry_stage(version_id: int, req: StageUpdateRequest):
        updated = lab_service.lab_db.update_version_stage(version_id, req.stage)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Model version {version_id} not found.")
        return updated

    @router.post("/registry/{version_id}/verify")
    def registry_verify(version_id: int):
        try:
            return lab_service.verify_checkpoint_reload(version_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    # ---- Historical Data Center (Binance Vision 2017+) ----
    @router.get("/datasets")
    def list_datasets():
        return {
            "datasets": lab_service.orchestrator.sync_datasets_metadata(),
            "download_state": lab_service.orchestrator.get_download_state(),
            "download_jobs": lab_service.lab_db.list_download_jobs(limit=15),
        }

    @router.post("/datasets/download")
    def download_datasets(req: HistoricalDownloadRequest = HistoricalDownloadRequest()):
        try:
            return lab_service.orchestrator.start_historical_download(
                symbols=list(req.symbols),
                max_months=req.max_months,
                resume=req.resume,
                blocking=False,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/datasets/validate")
    def validate_datasets():
        return {"datasets": lab_service.orchestrator.sync_datasets_metadata()}

    @router.post("/datasets/generate-features")
    def generate_features(req: HistoricalDownloadRequest = HistoricalDownloadRequest()):
        return lab_service.orchestrator.generate_features_for_datasets(symbols=list(req.symbols))

    # ---- Automated 72-Config Training Center (Start / Pause / Resume / Cancel) ----
    @router.get("/automated/matrix")
    def automated_matrix():
        return lab_service.orchestrator.get_72_config_matrix()

    @router.get("/automated/status")
    def automated_status():
        return {
            "orchestrator": lab_service.orchestrator.get_state(),
            "queue": lab_service.lab_db.list_queue_items(limit=100),
        }

    @router.post("/automated/start")
    def automated_start(req: AutomatedTrainBatchRequest = AutomatedTrainBatchRequest()):
        return lab_service.orchestrator.enqueue_and_start(
            symbols=list(req.symbols),
            model_keys=list(req.model_keys),
            timeframes=list(req.timeframes),
            epochs=req.epochs,
            batch_size=req.batch_size,
            seq_len=req.seq_len,
            skip_already_ready=req.skip_already_ready,
        )

    @router.post("/automated/pause")
    def automated_pause():
        return lab_service.orchestrator.pause()

    @router.post("/automated/resume")
    def automated_resume():
        return lab_service.orchestrator.resume()

    @router.post("/automated/cancel")
    def automated_cancel():
        return lab_service.orchestrator.cancel()

    # ---- Verified Atomic Checkpoints Registry (models/registry/...) ----
    @router.get("/checkpoints")
    def list_checkpoints(
        symbol: Optional[SymbolLiteral] = Query(default=None),
        timeframe: Optional[TimeframeLiteral] = Query(default=None),
        model_key: Optional[ModelKeyLiteral] = Query(default=None),
    ):
        return {
            "checkpoints": lab_service.lab_db.list_checkpoints(
                symbol=symbol, timeframe=timeframe, model_key=model_key, limit=200
            )
        }

    @router.post("/checkpoints/{checkpoint_id}/activate")
    def activate_checkpoint(checkpoint_id: str):
        ckpt = lab_service.lab_db.get_checkpoint(checkpoint_id)
        if not ckpt:
            raise HTTPException(status_code=404, detail=f"Checkpoint {checkpoint_id} not found.")
        check = lab_service.orchestrator.registry.verify_checkpoint_dir(ckpt["checkpoint_dir"])
        if not check["verified"]:
            raise HTTPException(status_code=422, detail=f"Integrity verification failed: {check['error']}")
        updated = lab_service.lab_db.activate_checkpoint_for_prediction(checkpoint_id)
        return {"activated": True, "checkpoint": updated, "verification": check}

    @router.post("/checkpoints/{checkpoint_id}/verify")
    def verify_checkpoint(checkpoint_id: str):
        ckpt = lab_service.lab_db.get_checkpoint(checkpoint_id)
        if not ckpt:
            raise HTTPException(status_code=404, detail=f"Checkpoint {checkpoint_id} not found.")
        return lab_service.orchestrator.registry.verify_checkpoint_dir(ckpt["checkpoint_dir"])

    return router
