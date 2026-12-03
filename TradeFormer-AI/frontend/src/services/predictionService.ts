import { api } from './api';
import type { SymbolCode } from '../types';

export interface HorizonForecast {
  horizon_minutes: number;
  predicted_log_return: number;
  predicted_price: number;
  expected_change_percent: number;
  direction: 'BULLISH' | 'BEARISH' | 'NEUTRAL';
  target_timestamp: string;
}

export interface MultiHorizonForecastResponse {
  symbol: SymbolCode | string;
  input_timeframe: string;
  model: string;
  model_version?: string;
  reference_price: number;
  reference_timestamp: string;
  forecast_generated_at: string;
  forecasts: {
    '5m': HorizonForecast;
    '15m': HorizonForecast;
    '30m': HorizonForecast;
  };
  model_status: string;
  data_status: string;
  data_validation?: Record<string, any>;
  recent_1m_prices?: Array<{
    timestamp: string;
    open_time: number;
    actual_price: number;
  }>;
}

export interface MultiHorizonStatusResponse {
  symbol: string;
  model_available: boolean;
  is_training: boolean;
  status: string;
  epoch: number;
  total_epochs: number;
  progress_pct: number;
  training_loss: number | null;
  validation_loss: number | null;
  best_val_loss: number | null;
  last_trained_at: string | null;
  device: string;
  model_version: string;
  message: string;
  error: string | null;
}

export interface HorizonMetricDetail {
  mae: number;
  rmse: number;
  directional_accuracy: number;
  mae_return_bps?: number;
  n_samples?: number;
}

export interface MultiHorizonMetricsResponse {
  symbol: string;
  model_name: string;
  model_version: string;
  data_timeframe: string;
  trained_at: string | null;
  device: string;
  validation: Record<'5m' | '15m' | '30m', HorizonMetricDetail>;
  test: Record<'5m' | '15m' | '30m', HorizonMetricDetail>;
  walk_forward?: {
    n_folds: number;
    aggregate: Record<'5m' | '15m' | '30m', HorizonMetricDetail>;
  } | null;
  training_summary: Record<string, any>;
}

function validateMultiHorizonResponse(data: any): MultiHorizonForecastResponse {
  if (
    !data ||
    typeof data.reference_price !== 'number' ||
    !data.forecasts ||
    !data.forecasts['5m'] ||
    !data.forecasts['15m'] ||
    !data.forecasts['30m']
  ) {
    throw new Error('Invalid multi-horizon forecast response structure received from backend.');
  }
  for (const key of ['5m', '15m', '30m'] as const) {
    const f = data.forecasts[key];
    if (
      typeof f.predicted_price !== 'number' ||
      !Number.isFinite(f.predicted_price) ||
      typeof f.expected_change_percent !== 'number'
    ) {
      throw new Error(`Invalid numeric forecast values for ${key} horizon.`);
    }
  }
  return data as MultiHorizonForecastResponse;
}

export async function fetchMultiHorizonPrediction(
  symbol: SymbolCode = 'BTCUSDT'
): Promise<MultiHorizonForecastResponse> {
  const res = await api.post('/api/predictions/multi-horizon', { symbol });
  return validateMultiHorizonResponse(res.data);
}

export async function fetchLatestMultiHorizonPrediction(
  symbol: SymbolCode = 'BTCUSDT'
): Promise<MultiHorizonForecastResponse> {
  const res = await api.get('/api/predictions/multi-horizon/latest', { params: { symbol } });
  return validateMultiHorizonResponse(res.data);
}

export async function fetchMultiHorizonStatus(
  symbol: SymbolCode = 'BTCUSDT'
): Promise<MultiHorizonStatusResponse> {
  const res = await api.get('/api/models/multi-horizon/status', { params: { symbol } });
  return res.data;
}

export async function startMultiHorizonTraining(payload: {
  symbol: SymbolCode;
  candles?: number;
  epochs?: number;
  batch_size?: number;
  run_walk_forward?: boolean;
}) {
  const res = await api.post('/api/models/multi-horizon/train', payload);
  return res.data;
}

export async function fetchMultiHorizonMetrics(
  symbol: SymbolCode = 'BTCUSDT'
): Promise<MultiHorizonMetricsResponse> {
  const res = await api.get('/api/models/multi-horizon/metrics', { params: { symbol } });
  return res.data;
}
