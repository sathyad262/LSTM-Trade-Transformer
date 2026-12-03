import axios from 'axios';
import type {
  AppSettings,
  BacktestResult,
  ModelKey,
  PredictionResult,
  SymbolCode,
  TimeframeCode,
} from '../types';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '';

export const api = axios.create({
  baseURL: API_BASE,
  timeout: 120000,
});

export const MarketAPI = {
  overview: () => api.get('/api/market/overview').then((r) => r.data),
  klines: (symbol: SymbolCode, timeframe: TimeframeCode, limit = 300, refresh = false) =>
    api
      .get('/api/market/klines', { params: { symbol, timeframe, limit, refresh } })
      .then((r) => r.data),
  indicators: (symbol: SymbolCode, timeframe: TimeframeCode, limit = 250) =>
    api
      .get('/api/market/indicators', { params: { symbol, timeframe, limit } })
      .then((r) => r.data),
  exportCsvUrl: (symbol: SymbolCode, timeframe: TimeframeCode, limit = 1000) =>
    `${API_BASE}/api/data/export?symbol=${symbol}&timeframe=${timeframe}&limit=${limit}`,
};

export const ModelAPI = {
  list: (symbol?: SymbolCode, timeframe?: TimeframeCode) =>
    api.get('/api/models', { params: { symbol, timeframe } }).then((r) => r.data),
  train: (payload: Record<string, any>) =>
    api.post('/api/models/train', payload).then((r) => r.data),
  trainingStatus: () => api.get('/api/models/training-status').then((r) => r.data),
};

export const PredictionAPI = {
  run: (symbol: SymbolCode, timeframe: TimeframeCode, model_key: ModelKey): Promise<PredictionResult> =>
    api.post('/api/predictions/run', { symbol, timeframe, model_key }).then((r) => r.data),
  history: (symbol?: SymbolCode, timeframe?: TimeframeCode, limit = 50) =>
    api
      .get('/api/predictions/history', { params: { symbol, timeframe, limit } })
      .then((r) => r.data),
};

export const AnalyticsAPI = {
  regime: (symbol: SymbolCode, timeframe: TimeframeCode, model_key: ModelKey) =>
    api.get('/api/regime/current', { params: { symbol, timeframe, model_key } }).then((r) => r.data),
  risk: (symbol: SymbolCode, timeframe: TimeframeCode, model_key: ModelKey) =>
    api.get('/api/risk/analysis', { params: { symbol, timeframe, model_key } }).then((r) => r.data),
  featureImportance: (symbol: SymbolCode, timeframe: TimeframeCode) =>
    api.get('/api/features/importance', { params: { symbol, timeframe } }).then((r) => r.data),
};

export const BacktestAPI = {
  run: (payload: {
    symbol: SymbolCode;
    timeframe: TimeframeCode;
    model_key: ModelKey;
    initial_capital: number;
    fee_rate: number;
    slippage_rate: number;
    position_size_pct: number;
    out_of_sample_only: boolean;
  }): Promise<BacktestResult> => api.post('/api/backtest/run', payload).then((r) => r.data),
  results: (limit = 20) =>
    api.get('/api/backtest/results', { params: { limit } }).then((r) => r.data),
};

export const SystemAPI = {
  status: () => api.get('/api/system/status').then((r) => r.data),
  getSettings: (): Promise<AppSettings> => api.get('/api/settings').then((r) => r.data),
  updateSettings: (updates: Partial<AppSettings>): Promise<AppSettings> =>
    api.put('/api/settings', updates).then((r) => r.data),
};
