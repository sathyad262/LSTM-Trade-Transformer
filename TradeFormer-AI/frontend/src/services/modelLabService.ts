import { api } from './api';
import type { ModelKey, SymbolCode, TimeframeCode } from '../types';

export const ModelLabAPI = {
  overview: (symbol: SymbolCode, timeframe: TimeframeCode) =>
    api.get('/api/model-lab/overview', { params: { symbol, timeframe } }).then((r) => r.data),

  architectures: () => api.get('/api/model-lab/architectures').then((r) => r.data),

  train: (payload: Record<string, any>) =>
    api.post('/api/model-lab/train', payload).then((r) => r.data),

  monitor: () => api.get('/api/model-lab/training/monitor').then((r) => r.data),

  benchmark: (symbol: SymbolCode, timeframe: TimeframeCode) =>
    api.get('/api/model-lab/benchmark', { params: { symbol, timeframe } }).then((r) => r.data),

  runBenchmark: (payload: {
    symbol: SymbolCode;
    timeframe: TimeframeCode;
    model_keys: ModelKey[];
    epochs: number;
    batch_size: number;
    use_pacf_lookback: boolean;
  }) => api.post('/api/model-lab/benchmark/run', payload).then((r) => r.data),

  ablation: (symbol: SymbolCode, timeframe: TimeframeCode) =>
    api.get('/api/model-lab/ablation', { params: { symbol, timeframe } }).then((r) => r.data),

  runAblation: (payload: {
    symbol: SymbolCode;
    timeframe: TimeframeCode;
    epochs: number;
    batch_size: number;
  }) => api.post('/api/model-lab/ablation/run', payload).then((r) => r.data),

  walkForward: (symbol: SymbolCode, timeframe: TimeframeCode) =>
    api.get('/api/model-lab/walk-forward', { params: { symbol, timeframe } }).then((r) => r.data),

  runWalkForward: (payload: {
    symbol: SymbolCode;
    timeframe: TimeframeCode;
    model_key: ModelKey;
    n_folds: number;
    fold_epochs: number;
  }) => api.post('/api/model-lab/walk-forward/run', payload).then((r) => r.data),

  explainability: (symbol: SymbolCode, timeframe: TimeframeCode, model_key: ModelKey) =>
    api
      .get('/api/model-lab/explainability', { params: { symbol, timeframe, model_key } })
      .then((r) => r.data),

  experiments: (symbol: SymbolCode, timeframe: TimeframeCode, limit = 50) =>
    api
      .get('/api/model-lab/experiments', { params: { symbol, timeframe, limit } })
      .then((r) => r.data),

  experimentDetail: (experimentId: number) =>
    api.get(`/api/model-lab/experiments/${experimentId}`).then((r) => r.data),

  registry: (symbol: SymbolCode, timeframe: TimeframeCode) =>
    api.get('/api/model-lab/registry', { params: { symbol, timeframe } }).then((r) => r.data),

  updateStage: (versionId: number, stage: 'Staging' | 'Production' | 'Archived') =>
    api.post(`/api/model-lab/registry/${versionId}/stage`, { stage }).then((r) => r.data),

  verifyCheckpoint: (versionId: number) =>
    api.post(`/api/model-lab/registry/${versionId}/verify`).then((r) => r.data),

  // Historical Data Center (Binance Vision 2017+)
  datasets: () => api.get('/api/model-lab/datasets').then((r) => r.data),
  downloadDatasets: (payload: { symbols?: string[]; max_months?: number | null; resume?: boolean }) =>
    api.post('/api/model-lab/datasets/download', payload).then((r) => r.data),
  validateDatasets: () => api.post('/api/model-lab/datasets/validate').then((r) => r.data),
  generateFeatures: (symbols?: string[]) =>
    api.post('/api/model-lab/datasets/generate-features', { symbols }).then((r) => r.data),

  // Automated 72-Config Training Center
  automatedMatrix: () => api.get('/api/model-lab/automated/matrix').then((r) => r.data),
  automatedStatus: () => api.get('/api/model-lab/automated/status').then((r) => r.data),
  automatedStart: (payload: {
    symbols: string[];
    model_keys: ModelKey[];
    timeframes: TimeframeCode[];
    epochs?: number;
    batch_size?: number;
    seq_len?: number;
    skip_already_ready?: boolean;
  }) => api.post('/api/model-lab/automated/start', payload).then((r) => r.data),
  automatedPause: () => api.post('/api/model-lab/automated/pause').then((r) => r.data),
  automatedResume: () => api.post('/api/model-lab/automated/resume').then((r) => r.data),
  automatedCancel: () => api.post('/api/model-lab/automated/cancel').then((r) => r.data),

  // Verified Atomic Checkpoints (models/registry/...)
  checkpoints: (symbol?: string, timeframe?: string, model_key?: string) =>
    api
      .get('/api/model-lab/checkpoints', { params: { symbol, timeframe, model_key } })
      .then((r) => r.data),
  activateCheckpoint: (checkpointId: string) =>
    api.post(`/api/model-lab/checkpoints/${checkpointId}/activate`).then((r) => r.data),
  verifyAtomicCheckpoint: (checkpointId: string) =>
    api.post(`/api/model-lab/checkpoints/${checkpointId}/verify`).then((r) => r.data),
};
