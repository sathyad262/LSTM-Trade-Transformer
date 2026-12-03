"""
Dedicated Model Lab SQLite persistence & additive migration module.

Creates ONLY the 7 Model Lab tables on the existing SQLite database without
modifying or deleting any existing market-data, prediction, or trading tables:
  1. model_lab_models
  2. model_lab_experiments
  3. model_lab_training_logs
  4. model_lab_metrics
  5. model_lab_ablation_results
  6. model_lab_walk_forward_results
  7. model_lab_model_versions
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.database.sqlite_db import SQLiteDatabase
from app.models.factory import list_model_specs


class ModelLabDatabase:
    """Repository managing all 7 persistent Model Lab tables via additive migrations."""

    def __init__(self, db: SQLiteDatabase):
        self.db = db
        self.run_migrations()
        self.seed_architectures()

    def run_migrations(self) -> None:
        """Additive-only schema migration preserving all existing tables and rows."""
        with self.db.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_lab_models (
                    model_key TEXT PRIMARY KEY,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    streams_json TEXT NOT NULL,
                    fusion TEXT NOT NULL,
                    is_optional INTEGER NOT NULL DEFAULT 0,
                    parameter_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_lab_experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_name TEXT NOT NULL,
                    experiment_type TEXT NOT NULL DEFAULT 'training',
                    model_key TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    status TEXT NOT NULL,
                    device TEXT NOT NULL,
                    lookback INTEGER NOT NULL,
                    lookback_mode TEXT NOT NULL,
                    epochs_configured INTEGER NOT NULL,
                    epochs_trained INTEGER NOT NULL DEFAULT 0,
                    best_val_loss REAL,
                    training_seconds REAL DEFAULT 0.0,
                    hyperparameters_json TEXT NOT NULL,
                    selected_features_json TEXT NOT NULL,
                    checkpoint_path TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY (model_key) REFERENCES model_lab_models(model_key)
                );

                CREATE INDEX IF NOT EXISTS idx_ml_exp_lookup
                ON model_lab_experiments(symbol, timeframe, model_key, created_at);

                CREATE TABLE IF NOT EXISTS model_lab_training_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    epoch INTEGER NOT NULL,
                    train_loss REAL NOT NULL,
                    val_loss REAL NOT NULL,
                    learning_rate REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES model_lab_experiments(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_ml_logs_exp
                ON model_lab_training_logs(experiment_id, epoch);

                CREATE TABLE IF NOT EXISTS model_lab_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    split TEXT NOT NULL,
                    mae REAL NOT NULL,
                    rmse REAL NOT NULL,
                    mape REAL NOT NULL,
                    r2 REAL NOT NULL,
                    r2_return REAL NOT NULL,
                    mda REAL NOT NULL,
                    regime_accuracy REAL NOT NULL,
                    regime_precision REAL NOT NULL,
                    regime_recall REAL NOT NULL,
                    regime_f1 REAL NOT NULL,
                    volatility_accuracy REAL NOT NULL,
                    confusion_matrix_json TEXT NOT NULL,
                    n_samples INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES model_lab_experiments(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_ml_metrics_exp
                ON model_lab_metrics(experiment_id, split);

                CREATE TABLE IF NOT EXISTS model_lab_ablation_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    study_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    variant_key TEXT NOT NULL,
                    variant_label TEXT NOT NULL,
                    description TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    lookback INTEGER NOT NULL,
                    best_val_loss REAL NOT NULL,
                    test_mae REAL NOT NULL,
                    test_rmse REAL NOT NULL,
                    test_r2 REAL NOT NULL,
                    test_mda REAL NOT NULL,
                    test_regime_acc REAL NOT NULL,
                    test_regime_f1 REAL NOT NULL,
                    training_seconds REAL NOT NULL,
                    device TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ml_ablation_lookup
                ON model_lab_ablation_results(symbol, timeframe, created_at);

                CREATE TABLE IF NOT EXISTS model_lab_walk_forward_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    n_folds INTEGER NOT NULL,
                    mean_rmse REAL NOT NULL,
                    mean_mae REAL NOT NULL,
                    mean_mda REAL NOT NULL,
                    mean_regime_accuracy REAL NOT NULL,
                    folds_json TEXT NOT NULL,
                    device TEXT NOT NULL,
                    training_seconds REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ml_wf_lookup
                ON model_lab_walk_forward_results(symbol, timeframe, model_key, created_at);

                CREATE TABLE IF NOT EXISTS model_lab_model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    model_key TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    version_tag TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT 'Staging',
                    checkpoint_path TEXT NOT NULL,
                    scaler_path TEXT NOT NULL,
                    parameter_count INTEGER NOT NULL,
                    test_mda REAL NOT NULL,
                    test_rmse REAL NOT NULL,
                    test_regime_acc REAL NOT NULL,
                    device TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES model_lab_experiments(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_ml_versions_lookup
                ON model_lab_model_versions(symbol, timeframe, model_key, created_at);

                CREATE TABLE IF NOT EXISTS model_lab_datasets (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    earliest_date TEXT,
                    latest_date TEXT,
                    total_candles INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    parquet_path TEXT,
                    validation_status TEXT NOT NULL DEFAULT 'MISSING',
                    validation_issues_json TEXT NOT NULL DEFAULT '[]',
                    dataset_version TEXT,
                    features_generated INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, timeframe)
                );

                CREATE TABLE IF NOT EXISTS model_lab_download_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    status TEXT NOT NULL,
                    months_total INTEGER NOT NULL DEFAULT 0,
                    months_done INTEGER NOT NULL DEFAULT 0,
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    candles_downloaded INTEGER NOT NULL DEFAULT 0,
                    current_month TEXT,
                    error_message TEXT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS model_lab_checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    architecture TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    version TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'NOT TRAINED',
                    is_active_for_prediction INTEGER NOT NULL DEFAULT 0,
                    checkpoint_dir TEXT NOT NULL,
                    weights_path TEXT NOT NULL,
                    scaler_path TEXT NOT NULL,
                    metadata_path TEXT NOT NULL,
                    sha256_weights TEXT NOT NULL,
                    parameter_count INTEGER NOT NULL DEFAULT 0,
                    inference_latency_ms REAL NOT NULL DEFAULT 0.0,
                    dataset_version TEXT,
                    training_date_start TEXT,
                    training_date_end TEXT,
                    val_metrics_json TEXT NOT NULL DEFAULT '{}',
                    test_metrics_json TEXT NOT NULL DEFAULT '{}',
                    horizon_metrics_json TEXT NOT NULL DEFAULT '{}',
                    device TEXT NOT NULL DEFAULT 'cpu',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ml_ckpt_exact
                ON model_lab_checkpoints(symbol, model_key, timeframe, status, is_active_for_prediction);

                CREATE TABLE IF NOT EXISTS model_lab_training_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'QUEUED',
                    epochs INTEGER NOT NULL DEFAULT 25,
                    batch_size INTEGER NOT NULL DEFAULT 32,
                    seq_len INTEGER NOT NULL DEFAULT 60,
                    checkpoint_id TEXT,
                    best_val_loss REAL,
                    training_seconds REAL DEFAULT 0.0,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ml_queue_batch
                ON model_lab_training_queue(batch_id, status);
                """
            )

    def seed_architectures(self) -> None:
        """Register all 6 genuine PyTorch architectures with actual computed parameter counts."""
        now = datetime.now(timezone.utc).isoformat()
        specs = list_model_specs(sample_input_dim=16)
        with self.db.connect() as conn:
            for sp in specs:
                conn.execute(
                    """
                    INSERT INTO model_lab_models (
                        model_key, code, name, category, description,
                        streams_json, fusion, is_optional, parameter_count, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(model_key) DO UPDATE SET
                        code = excluded.code,
                        name = excluded.name,
                        category = excluded.category,
                        description = excluded.description,
                        streams_json = excluded.streams_json,
                        fusion = excluded.fusion,
                        is_optional = excluded.is_optional,
                        parameter_count = excluded.parameter_count,
                        updated_at = excluded.updated_at
                    """,
                    (
                        sp["key"],
                        sp["code"],
                        sp["name"],
                        sp["category"],
                        sp["description"],
                        json.dumps(sp["streams"]),
                        sp["fusion"],
                        1 if sp["optional"] else 0,
                        int(sp["parameter_count"]),
                        now,
                    ),
                )

    def list_registered_models(self) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM model_lab_models ORDER BY code ASC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["streams"] = json.loads(item.pop("streams_json"))
            item["optional"] = bool(item.pop("is_optional"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Experiments & Epoch Training Logs
    # ------------------------------------------------------------------
    def create_experiment(
        self,
        experiment_name: str,
        experiment_type: str,
        model_key: str,
        model_name: str,
        symbol: str,
        timeframe: str,
        device: str,
        lookback: int,
        lookback_mode: str,
        epochs_configured: int,
        hyperparameters: Dict[str, Any],
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_lab_experiments (
                    experiment_name, experiment_type, model_key, model_name,
                    symbol, timeframe, status, device, lookback, lookback_mode,
                    epochs_configured, hyperparameters_json, selected_features_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, '[]', ?)
                """,
                (
                    experiment_name,
                    experiment_type,
                    model_key,
                    model_name,
                    symbol.upper(),
                    timeframe,
                    device,
                    int(lookback),
                    lookback_mode,
                    int(epochs_configured),
                    json.dumps(hyperparameters),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def append_training_log(
        self, experiment_id: int, epoch: int, train_loss: float, val_loss: float, learning_rate: float
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO model_lab_training_logs (
                    experiment_id, epoch, train_loss, val_loss, learning_rate, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (experiment_id, int(epoch), float(train_loss), float(val_loss), float(learning_rate), now),
            )

    def complete_experiment(
        self,
        experiment_id: int,
        status: str,
        lookback: int,
        lookback_mode: str,
        epochs_trained: int,
        best_val_loss: Optional[float],
        training_seconds: float,
        selected_features: List[str],
        checkpoint_path: Optional[str],
        error_message: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE model_lab_experiments
                SET status = ?, lookback = ?, lookback_mode = ?, epochs_trained = ?,
                    best_val_loss = ?, training_seconds = ?, selected_features_json = ?,
                    checkpoint_path = ?, error_message = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    int(lookback),
                    lookback_mode,
                    int(epochs_trained),
                    float(best_val_loss) if best_val_loss is not None else None,
                    float(training_seconds),
                    json.dumps(selected_features),
                    checkpoint_path,
                    error_message,
                    now,
                    int(experiment_id),
                ),
            )

    def save_experiment_metrics(self, experiment_id: int, split: str, metrics: Dict[str, Any]) -> None:
        if not metrics:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO model_lab_metrics (
                    experiment_id, split, mae, rmse, mape, r2, r2_return, mda,
                    regime_accuracy, regime_precision, regime_recall, regime_f1,
                    volatility_accuracy, confusion_matrix_json, n_samples, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(experiment_id),
                    split,
                    float(metrics.get("mae", 0.0)),
                    float(metrics.get("rmse", 0.0)),
                    float(metrics.get("mape", 0.0)),
                    float(metrics.get("r2", 0.0)),
                    float(metrics.get("r2_return", 0.0)),
                    float(metrics.get("mda", 0.0)),
                    float(metrics.get("regime_accuracy", 0.0)),
                    float(metrics.get("regime_precision", 0.0)),
                    float(metrics.get("regime_recall", 0.0)),
                    float(metrics.get("regime_f1", 0.0)),
                    float(metrics.get("volatility_accuracy", 0.0)),
                    json.dumps(metrics.get("confusion_matrix", [])),
                    int(metrics.get("n_samples", 0)),
                    now,
                ),
            )

    def get_training_logs(self, experiment_id: int) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT epoch, train_loss, val_loss, learning_rate, created_at
                FROM model_lab_training_logs
                WHERE experiment_id = ?
                ORDER BY epoch ASC
                """,
                (int(experiment_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_experiment_metrics(self, experiment_id: int) -> Dict[str, Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_lab_metrics WHERE experiment_id = ?",
                (int(experiment_id),),
            ).fetchall()
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            d["confusion_matrix"] = json.loads(d.pop("confusion_matrix_json"))
            out[d["split"]] = d
        return out

    def list_experiments(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM model_lab_experiments {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["hyperparameters"] = json.loads(item.pop("hyperparameters_json"))
            item["selected_features"] = json.loads(item.pop("selected_features_json"))
            item["metrics"] = self.get_experiment_metrics(item["id"])
            out.append(item)
        return out

    def get_experiment_detail(self, experiment_id: int) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_lab_experiments WHERE id = ?", (int(experiment_id),)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["hyperparameters"] = json.loads(item.pop("hyperparameters_json"))
        item["selected_features"] = json.loads(item.pop("selected_features_json"))
        item["metrics"] = self.get_experiment_metrics(item["id"])
        item["logs"] = self.get_training_logs(item["id"])
        return item

    # ------------------------------------------------------------------
    # Ablation Results
    # ------------------------------------------------------------------
    def save_ablation_result(self, payload: Dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_lab_ablation_results (
                    study_id, symbol, timeframe, variant_key, variant_label, description,
                    model_key, lookback, best_val_loss, test_mae, test_rmse, test_r2,
                    test_mda, test_regime_acc, test_regime_f1, training_seconds, device,
                    config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["study_id"],
                    payload["symbol"].upper(),
                    payload["timeframe"],
                    payload["variant_key"],
                    payload["variant_label"],
                    payload["description"],
                    payload["model_key"],
                    int(payload["lookback"]),
                    float(payload["best_val_loss"]),
                    float(payload["test_mae"]),
                    float(payload["test_rmse"]),
                    float(payload["test_r2"]),
                    float(payload["test_mda"]),
                    float(payload["test_regime_acc"]),
                    float(payload["test_regime_f1"]),
                    float(payload["training_seconds"]),
                    payload["device"],
                    json.dumps(payload.get("config", {})),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_ablation_results(
        self, symbol: Optional[str] = None, timeframe: Optional[str] = None, limit: int = 40
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM model_lab_ablation_results {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["config"] = json.loads(item.pop("config_json"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Walk-Forward Results
    # ------------------------------------------------------------------
    def save_walk_forward_result(self, payload: Dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_lab_walk_forward_results (
                    symbol, timeframe, model_key, model_name, n_folds,
                    mean_rmse, mean_mae, mean_mda, mean_regime_accuracy,
                    folds_json, device, training_seconds, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["symbol"].upper(),
                    payload["timeframe"],
                    payload["model_key"],
                    payload["model_name"],
                    int(payload["n_folds"]),
                    float(payload["mean_rmse"]),
                    float(payload["mean_mae"]),
                    float(payload["mean_mda"]),
                    float(payload["mean_regime_accuracy"]),
                    json.dumps(payload["folds"]),
                    payload["device"],
                    float(payload["training_seconds"]),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_walk_forward_results(
        self, symbol: Optional[str] = None, timeframe: Optional[str] = None, limit: int = 20
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM model_lab_walk_forward_results {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["folds"] = json.loads(item.pop("folds_json"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Model Registry Versions
    # ------------------------------------------------------------------
    def register_model_version(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM model_lab_model_versions
                WHERE model_key = ? AND symbol = ? AND timeframe = ?
                """,
                (payload["model_key"], payload["symbol"].upper(), payload["timeframe"]),
            ).fetchone()
            next_num = int(row["cnt"]) + 1 if row else 1
            version_tag = f"v1.{next_num}.0"
            stage = payload.get("stage", "Staging")
            cur = conn.execute(
                """
                INSERT INTO model_lab_model_versions (
                    experiment_id, model_key, model_name, symbol, timeframe,
                    version_tag, stage, checkpoint_path, scaler_path,
                    parameter_count, test_mda, test_rmse, test_regime_acc, device, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(payload["experiment_id"]),
                    payload["model_key"],
                    payload["model_name"],
                    payload["symbol"].upper(),
                    payload["timeframe"],
                    version_tag,
                    stage,
                    payload["checkpoint_path"],
                    payload["scaler_path"],
                    int(payload["parameter_count"]),
                    float(payload["test_mda"]),
                    float(payload["test_rmse"]),
                    float(payload["test_regime_acc"]),
                    payload["device"],
                    now,
                ),
            )
            vid = int(cur.lastrowid)
        return self.get_model_version(vid)

    def get_model_version(self, version_id: int) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_lab_model_versions WHERE id = ?", (int(version_id),)
            ).fetchone()
        return dict(row) if row else None

    def list_model_versions(
        self, symbol: Optional[str] = None, timeframe: Optional[str] = None, limit: int = 50
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM model_lab_model_versions {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def update_version_stage(self, version_id: int, new_stage: str) -> Optional[Dict[str, Any]]:
        ver = self.get_model_version(version_id)
        if not ver:
            return None
        with self.db.connect() as conn:
            if new_stage == "Production":
                # Demote any existing Production version for the same symbol/timeframe/model_key to Archived
                conn.execute(
                    """
                    UPDATE model_lab_model_versions
                    SET stage = 'Archived'
                    WHERE symbol = ? AND timeframe = ? AND model_key = ? AND stage = 'Production' AND id != ?
                    """,
                    (ver["symbol"], ver["timeframe"], ver["model_key"], int(version_id)),
                )
            conn.execute(
                "UPDATE model_lab_model_versions SET stage = ? WHERE id = ?",
                (new_stage, int(version_id)),
            )
        return self.get_model_version(version_id)

    # ------------------------------------------------------------------
    # Historical Datasets, Download Jobs, Verified Checkpoints & 72-Config Queue
    # ------------------------------------------------------------------
    def upsert_dataset_record(self, info: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO model_lab_datasets (
                    symbol, timeframe, earliest_date, latest_date, total_candles,
                    size_bytes, parquet_path, validation_status, validation_issues_json,
                    dataset_version, features_generated, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe) DO UPDATE SET
                    earliest_date = excluded.earliest_date,
                    latest_date = excluded.latest_date,
                    total_candles = excluded.total_candles,
                    size_bytes = excluded.size_bytes,
                    parquet_path = excluded.parquet_path,
                    validation_status = excluded.validation_status,
                    validation_issues_json = excluded.validation_issues_json,
                    dataset_version = excluded.dataset_version,
                    features_generated = excluded.features_generated,
                    updated_at = excluded.updated_at
                """,
                (
                    info["symbol"].upper(),
                    info["timeframe"].lower(),
                    info.get("earliest_date"),
                    info.get("latest_date"),
                    int(info.get("total_candles", 0)),
                    int(info.get("size_bytes", 0)),
                    info.get("parquet_path"),
                    info.get("validation_status", "MISSING"),
                    json.dumps(info.get("issues", [])),
                    info.get("dataset_version"),
                    1 if info.get("features_generated") else 0,
                    now,
                ),
            )

    def create_download_job(self, symbol: str, months_total: int = 0) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_lab_download_jobs (
                    symbol, status, months_total, months_done, progress_pct, candles_downloaded, started_at
                ) VALUES (?, 'DOWNLOADING', ?, 0, 0.0, 0, ?)
                """,
                (symbol.upper(), int(months_total), now),
            )
            return int(cur.lastrowid)

    def update_download_job(
        self,
        job_id: int,
        status: str,
        months_total: int,
        months_done: int,
        candles_downloaded: int,
        current_month: Optional[str] = None,
        error_message: Optional[str] = None,
        completed: bool = False,
    ) -> None:
        pct = round((months_done / max(1, months_total)) * 100.0, 1) if months_total > 0 else 0.0
        comp_at = datetime.now(timezone.utc).isoformat() if completed else None
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE model_lab_download_jobs
                SET status = ?, months_total = ?, months_done = ?, progress_pct = ?,
                    candles_downloaded = ?, current_month = ?, error_message = ?,
                    completed_at = COALESCE(?, completed_at)
                WHERE id = ?
                """,
                (
                    status,
                    int(months_total),
                    int(months_done),
                    pct,
                    int(candles_downloaded),
                    current_month,
                    error_message,
                    comp_at,
                    int(job_id),
                ),
            )

    def list_download_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_lab_download_jobs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def register_verified_checkpoint(self, meta: Dict[str, Any], activate: bool = True) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        sym = meta["asset"].upper()
        mk = meta["model_key"].lower()
        tf = meta["market_timeframe"].lower()
        with self.db.connect() as conn:
            if activate:
                conn.execute(
                    """
                    UPDATE model_lab_checkpoints
                    SET is_active_for_prediction = 0
                    WHERE symbol = ? AND model_key = ? AND timeframe = ?
                    """,
                    (sym, mk, tf),
                )
            conn.execute(
                """
                INSERT INTO model_lab_checkpoints (
                    checkpoint_id, symbol, model_key, architecture, timeframe, version,
                    status, is_active_for_prediction, checkpoint_dir, weights_path,
                    scaler_path, metadata_path, sha256_weights, parameter_count,
                    inference_latency_ms, dataset_version, training_date_start,
                    training_date_end, val_metrics_json, test_metrics_json,
                    horizon_metrics_json, device, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'READY FOR PREDICTION', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(checkpoint_id) DO UPDATE SET
                    status = excluded.status,
                    is_active_for_prediction = excluded.is_active_for_prediction,
                    inference_latency_ms = excluded.inference_latency_ms,
                    val_metrics_json = excluded.val_metrics_json,
                    test_metrics_json = excluded.test_metrics_json,
                    horizon_metrics_json = excluded.horizon_metrics_json
                """,
                (
                    meta["checkpoint_id"],
                    sym,
                    mk,
                    meta["architecture"],
                    tf,
                    meta["version"],
                    1 if activate else 0,
                    meta["checkpoint_dir"],
                    meta["weights_path"],
                    meta["scaler_path"],
                    meta["metadata_path"],
                    meta["sha256_weights"],
                    int(meta.get("parameter_count", 0)),
                    float(meta.get("inference_latency_ms", 0.0)),
                    meta.get("dataset_version"),
                    meta.get("training_date_range", {}).get("start"),
                    meta.get("training_date_range", {}).get("end"),
                    json.dumps(meta.get("validation_metrics", {})),
                    json.dumps(meta.get("test_metrics", {})),
                    json.dumps(meta.get("horizon_metrics", {})),
                    meta.get("device", "cpu"),
                    meta.get("training_timestamp", now),
                ),
            )
        return self.get_checkpoint(meta["checkpoint_id"])

    def _hydrate_checkpoint(self, row) -> Dict[str, Any]:
        d = dict(row)
        d["is_active_for_prediction"] = bool(d["is_active_for_prediction"])
        d["val_metrics"] = json.loads(d.pop("val_metrics_json"))
        d["test_metrics"] = json.loads(d.pop("test_metrics_json"))
        d["horizon_metrics"] = json.loads(d.pop("horizon_metrics_json"))
        return d

    def get_checkpoint(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_lab_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
            ).fetchone()
        return self._hydrate_checkpoint(row) if row else None

    def get_active_checkpoint(
        self, symbol: str, model_key: str, timeframe: str
    ) -> Optional[Dict[str, Any]]:
        """Strict exact-match lookup on (symbol, model_key, timeframe) with READY FOR PREDICTION status."""
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM model_lab_checkpoints
                WHERE symbol = ? AND model_key = ? AND timeframe = ?
                  AND status = 'READY FOR PREDICTION'
                ORDER BY is_active_for_prediction DESC, created_at DESC
                LIMIT 1
                """,
                (symbol.upper(), model_key.lower(), timeframe.lower()),
            ).fetchone()
        return self._hydrate_checkpoint(row) if row else None

    def activate_checkpoint_for_prediction(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        ckpt = self.get_checkpoint(checkpoint_id)
        if not ckpt or ckpt["status"] != "READY FOR PREDICTION":
            return None
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE model_lab_checkpoints
                SET is_active_for_prediction = 0
                WHERE symbol = ? AND model_key = ? AND timeframe = ?
                """,
                (ckpt["symbol"], ckpt["model_key"], ckpt["timeframe"]),
            )
            conn.execute(
                "UPDATE model_lab_checkpoints SET is_active_for_prediction = 1 WHERE checkpoint_id = ?",
                (checkpoint_id,),
            )
        return self.get_checkpoint(checkpoint_id)

    def list_checkpoints(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        model_key: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe.lower())
        if model_key:
            clauses.append("model_key = ?")
            params.append(model_key.lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM model_lab_checkpoints {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._hydrate_checkpoint(r) for r in rows]

    # ------------------------------------------------------------------
    # Persistent 72-Config Training Queue (Pause / Resume / Cancel / Restart Recovery)
    # ------------------------------------------------------------------
    def enqueue_training_batch(
        self,
        batch_id: str,
        configs: List[Dict[str, Any]],
        epochs: int = 25,
        batch_size: int = 32,
        seq_len: int = 60,
    ) -> List[int]:
        now = datetime.now(timezone.utc).isoformat()
        ids: List[int] = []
        with self.db.connect() as conn:
            for c in configs:
                cur = conn.execute(
                    """
                    INSERT INTO model_lab_training_queue (
                        batch_id, symbol, model_key, timeframe, status,
                        epochs, batch_size, seq_len, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?)
                    """,
                    (
                        batch_id,
                        c["symbol"].upper(),
                        c["model_key"].lower(),
                        c["timeframe"].lower(),
                        int(epochs),
                        int(batch_size),
                        int(seq_len),
                        now,
                        now,
                    ),
                )
                ids.append(int(cur.lastrowid))
        return ids

    def update_queue_item(
        self,
        item_id: int,
        status: str,
        checkpoint_id: Optional[str] = None,
        best_val_loss: Optional[float] = None,
        training_seconds: Optional[float] = None,
        error_message: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE model_lab_training_queue
                SET status = ?,
                    checkpoint_id = COALESCE(?, checkpoint_id),
                    best_val_loss = COALESCE(?, best_val_loss),
                    training_seconds = COALESCE(?, training_seconds),
                    error_message = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (status, checkpoint_id, best_val_loss, training_seconds, error_message, now, int(item_id)),
            )

    def recover_interrupted_queue_items(self) -> int:
        """On restart, reset any in-progress states back to QUEUED (never mark incomplete as ready)."""
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                UPDATE model_lab_training_queue
                SET status = 'QUEUED', updated_at = ?
                WHERE status IN ('DOWNLOADING', 'PREPROCESSING', 'TRAINING', 'VALIDATING', 'CHECKPOINT SAVED')
                """,
                (now,),
            )
            return int(cur.rowcount)

    def list_queue_items(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_lab_training_queue ORDER BY id ASC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_next_queued_item(self) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_lab_training_queue WHERE status = 'QUEUED' ORDER BY id ASC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def cancel_pending_queue_items(self) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE model_lab_training_queue SET status = 'FAILED', error_message = 'Cancelled by user', updated_at = ? WHERE status = 'QUEUED'",
                (now,),
            )
            return int(cur.rowcount)
