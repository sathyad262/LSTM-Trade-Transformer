"""Pydantic request validation schemas for TradeFormer AI REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


SymbolLiteral = Literal["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
TimeframeLiteral = Literal["15m", "1h", "4h", "1d"]
AllTimeframeLiteral = Literal["1m", "15m", "1h", "4h", "1d"]
ModelKeyLiteral = Literal["lstm", "gru", "transformer", "hybrid_lstm", "hybrid_gru", "hybrid_three_stream"]
ScalerLiteral = Literal["hybrid", "standard", "robust", "minmax"]


class _TradeFormerBase(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class TrainModelRequest(_TradeFormerBase):
    symbol: SymbolLiteral = "BTCUSDT"
    timeframe: TimeframeLiteral = "1h"
    model_key: ModelKeyLiteral = "hybrid_lstm"
    d_model: int = Field(default=32, ge=16, le=64)
    num_heads: int = Field(default=4, ge=1, le=8)
    hidden_size: int = Field(default=16, ge=8, le=64)
    dropout: float = Field(default=0.2, ge=0.0, le=0.5)
    learning_rate: float = Field(default=0.001, gt=1e-5, le=0.05)
    weight_decay: float = Field(default=0.0001, ge=0.0, le=0.05)
    batch_size: int = Field(default=32, ge=8, le=128)
    epochs: int = Field(default=30, ge=3, le=120)
    patience: int = Field(default=8, ge=2, le=30)
    lookback: int = Field(default=60, ge=16, le=120)
    use_pacf_lookback: bool = True
    scaler_mode: ScalerLiteral = "hybrid"
    huber_delta: float = Field(default=1.0, gt=0.05, le=5.0)
    lambda_base: float = Field(default=0.1, ge=0.0, le=2.0)
    lambda_max: float = Field(default=1.5, ge=0.1, le=5.0)
    alpha: float = Field(default=1.0, ge=0.1, le=5.0)
    beta: float = Field(default=0.45, ge=0.0, le=3.0)
    gamma: float = Field(default=0.30, ge=0.0, le=3.0)
    eta: float = Field(default=0.25, ge=0.0, le=3.0)
    run_walk_forward: bool = False
    use_optuna: bool = False
    optuna_trials: int = Field(default=4, ge=2, le=15)


class PredictionRequest(_TradeFormerBase):
    symbol: SymbolLiteral = "BTCUSDT"
    timeframe: TimeframeLiteral = "1h"
    model_key: ModelKeyLiteral = "hybrid_lstm"


class BacktestRequest(_TradeFormerBase):
    symbol: SymbolLiteral = "BTCUSDT"
    timeframe: TimeframeLiteral = "1h"
    model_key: ModelKeyLiteral = "hybrid_lstm"
    initial_capital: float = Field(default=10000.0, ge=100.0, le=10000000.0)
    fee_rate: float = Field(default=0.001, ge=0.0, le=0.02)
    slippage_rate: float = Field(default=0.0005, ge=0.0, le=0.02)
    position_size_pct: float = Field(default=20.0, ge=1.0, le=100.0)
    start_time_ms: Optional[int] = None
    end_time_ms: Optional[int] = None
    out_of_sample_only: bool = True


class SettingsUpdateRequest(BaseModel):
    default_symbol: Optional[SymbolLiteral] = None
    default_timeframe: Optional[TimeframeLiteral] = None
    default_model: Optional[ModelKeyLiteral] = None
    buy_return_threshold: Optional[float] = Field(default=None, ge=0.0, le=0.1)
    sell_return_threshold: Optional[float] = Field(default=None, ge=-0.1, le=0.0)
    min_regime_probability: Optional[float] = Field(default=None, ge=0.2, le=0.95)
    max_risk_score: Optional[float] = Field(default=None, ge=10.0, le=100.0)
    risk_per_trade_pct: Optional[float] = Field(default=None, ge=0.1, le=10.0)
    max_position_exposure_pct: Optional[float] = Field(default=None, ge=1.0, le=100.0)
    max_drawdown_pct: Optional[float] = Field(default=None, ge=1.0, le=60.0)
    stop_loss_atr_mult: Optional[float] = Field(default=None, ge=0.5, le=6.0)
    take_profit_atr_mult: Optional[float] = Field(default=None, ge=0.5, le=10.0)


# ---------------------------------------------------------------------
# Multi-Horizon (5m / 15m / 30m) Schemas
# ---------------------------------------------------------------------
class MultiHorizonPredictRequest(_TradeFormerBase):
    symbol: SymbolLiteral = "BTCUSDT"


class MultiHorizonTrainRequest(_TradeFormerBase):
    symbol: SymbolLiteral = "BTCUSDT"
    candles: int = Field(default=2500, ge=600, le=10000)
    seq_len: int = Field(default=60, ge=30, le=120)
    batch_size: int = Field(default=32, ge=16, le=64)
    epochs: int = Field(default=50, ge=5, le=100)
    learning_rate: float = Field(default=0.001, gt=1e-5, le=0.05)
    weight_decay: float = Field(default=0.0001, ge=0.0, le=0.05)
    dropout: float = Field(default=0.2, ge=0.0, le=0.5)
    early_stopping_patience: int = Field(default=8, ge=3, le=20)
    run_walk_forward: bool = True


class HorizonForecastItem(_TradeFormerBase):
    horizon_minutes: int
    predicted_log_return: float
    predicted_price: float
    expected_change_percent: float
    direction: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    target_timestamp: str


class MultiHorizonForecastResponse(_TradeFormerBase):
    symbol: str
    input_timeframe: str
    model: str
    model_version: str = "1.0.0"
    reference_price: float
    reference_timestamp: str
    forecast_generated_at: str
    forecasts: Dict[str, HorizonForecastItem]
    model_status: str
    data_status: str
    data_validation: Optional[Dict[str, Any]] = None
    recent_1m_prices: Optional[List[Dict[str, Any]]] = None


class MultiHorizonStatusResponse(_TradeFormerBase):
    symbol: str
    model_available: bool
    is_training: bool
    status: str
    epoch: int
    total_epochs: int
    progress_pct: float
    training_loss: Optional[float] = None
    validation_loss: Optional[float] = None
    best_val_loss: Optional[float] = None
    last_trained_at: Optional[str] = None
    device: str
    model_version: str
    message: str
    error: Optional[str] = None


class MultiHorizonMetricsResponse(_TradeFormerBase):
    symbol: str
    model_name: str
    model_version: str
    data_timeframe: str
    trained_at: Optional[str] = None
    device: str
    validation: Dict[str, Any]
    test: Dict[str, Any]
    walk_forward: Optional[Dict[str, Any]] = None
    training_summary: Dict[str, Any]
