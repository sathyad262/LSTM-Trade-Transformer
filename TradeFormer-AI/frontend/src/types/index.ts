export type SymbolCode = 'BTCUSDT' | 'ETHUSDT' | 'SOLUSDT';
export type TimeframeCode = '15m' | '1h' | '4h' | '1d';
export type ModelKey =
  | 'lstm'
  | 'gru'
  | 'transformer'
  | 'hybrid_lstm'
  | 'hybrid_gru'
  | 'hybrid_three_stream';

export type PageId =
  | 'overview'
  | 'prediction'
  | 'regime'
  | 'technical'
  | 'risk'
  | 'signals'
  | 'modellab'
  | 'backtesting'
  | 'explorer'
  | 'settings';

export interface TickerItem {
  symbol: SymbolCode;
  price: number;
  change_24h_pct: number;
  change_24h_abs: number;
  high_24h: number;
  low_24h: number;
  volume_24h: number;
  quote_volume_24h: number;
  num_trades_24h: number;
  data_source: string;
  live_ws?: boolean;
}

export interface CandleRecord {
  open_time: number;
  close_time?: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  quote_volume?: number;
  num_trades?: number;
  sma_20?: number | null;
  sma_50?: number | null;
  ema_9?: number | null;
  ema_21?: number | null;
  ema_50?: number | null;
  ema_200?: number | null;
  rsi_14?: number | null;
  macd?: number | null;
  macd_signal?: number | null;
  macd_hist?: number | null;
  stoch_k?: number | null;
  stoch_d?: number | null;
  atr_14?: number | null;
  atr_pct?: number | null;
  bb_upper?: number | null;
  bb_lower?: number | null;
  bb_width?: number | null;
  rolling_std_20?: number | null;
  obv?: number | null;
  vwap?: number | null;
  mfi_14?: number | null;
  volume_ma_20?: number | null;
  volume_change_pct?: number | null;
  log_return?: number | null;
}

export interface ModelSpec {
  key: ModelKey;
  code: string;
  name: string;
  category: string;
  description: string;
  streams: string[];
  fusion: string;
  optional: boolean;
  parameter_count: number;
  trained: boolean;
  latest_run?: ModelRun | null;
}

export interface ModelRun {
  id: number;
  model_key: ModelKey;
  model_name: string;
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  checkpoint_path: string;
  lookback: number;
  lookback_mode: string;
  epochs_trained: number;
  best_val_loss: number;
  metrics: {
    train: Record<string, any>;
    val: Record<string, any>;
    test: Record<string, any>;
    pacf?: Record<string, any>;
    parameter_count?: number;
    device?: string;
    training_seconds?: number;
    hyperparameters?: Record<string, any>;
  };
  history: Array<{ epoch: number; train_loss: number; val_loss: number }>;
  selected_features: string[];
  shap_importance: Array<{
    feature: string;
    shap_importance: number;
    xgb_importance?: number;
    selected: boolean;
  }>;
  walk_forward?: any;
  created_at: string;
}

export interface PredictionResult {
  id?: number;
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  model_key: ModelKey;
  model_name?: string;
  candle_time: number;
  candle_mode?: string;
  current_price: number;
  predicted_log_return: number;
  predicted_price: number;
  expected_pct_change: number;
  regime: 'Bullish' | 'Bearish' | 'Sideways' | string;
  bullish_prob: number;
  bearish_prob: number;
  sideways_prob: number;
  confidence: number;
  confidence_note?: string;
  predicted_volatility: number;
  volatility_class: string;
  risk_score: number;
  risk_level?: string;
  signal: 'BUY' | 'SELL' | 'HOLD';
  entry_price: number;
  stop_loss: number;
  take_profit: number;
  position_size_pct: number;
  risk_reward_ratio?: number;
  rationale?: string;
  data_source?: string;
  created_at?: string;
  actual_vs_predicted?: Array<{
    open_time: number;
    actual_price: number;
    predicted_price: number;
    predicted_log_return: number;
    actual_log_return: number;
    risk_score: number;
  }>;
  regime_history?: Array<{
    open_time: number;
    close: number;
    regime: string;
    bearish_prob: number;
    sideways_prob: number;
    bullish_prob: number;
  }>;
}

export interface BacktestResult {
  id?: number;
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  model_key: ModelKey;
  initial_capital: number;
  fee_rate: number;
  slippage_rate: number;
  metrics: {
    initial_capital: number;
    final_equity: number;
    net_profit: number;
    total_return_pct: number;
    buy_and_hold_return_pct: number;
    sharpe_ratio: number;
    sortino_ratio: number;
    max_drawdown_pct: number;
    win_rate_pct: number;
    profit_factor: number;
    num_trades: number;
    avg_trade_return_pct: number;
    test_candles: number;
    out_of_sample_only: boolean;
  };
  equity_curve: Array<{
    open_time: number;
    equity: number;
    drawdown_pct: number;
    price: number;
  }>;
  trades: Array<{
    side: 'LONG' | 'SHORT';
    entry_time: number;
    exit_time: number;
    entry_price: number;
    exit_price: number;
    position_size_pct: number;
    notional: number;
    pnl: number;
    return_pct: number;
    exit_reason: string;
  }>;
  created_at?: string;
}

export interface AppSettings {
  default_symbol: SymbolCode;
  default_timeframe: TimeframeCode;
  default_model: ModelKey;
  buy_return_threshold: number;
  sell_return_threshold: number;
  min_regime_probability: number;
  max_risk_score: number;
  risk_per_trade_pct: number;
  max_position_exposure_pct: number;
  max_drawdown_pct: number;
  stop_loss_atr_mult: number;
  take_profit_atr_mult: number;
  paper_trading_only: boolean;
}
