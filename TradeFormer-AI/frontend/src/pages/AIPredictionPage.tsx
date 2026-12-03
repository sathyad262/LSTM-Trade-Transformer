import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  Brain,
  Clock,
  Cpu,
  Loader2,
  Minus,
  Play,
  RefreshCw,
} from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MetricCard } from '../components/MetricCard';
import { SectionCard } from '../components/SectionCard';
import { StatusBadge } from '../components/StatusBadge';
import { PredictionAPI } from '../services/api';
import {
  fetchLatestMultiHorizonPrediction,
  fetchMultiHorizonMetrics,
  fetchMultiHorizonPrediction,
  fetchMultiHorizonStatus,
  startMultiHorizonTraining,
  type HorizonForecast,
  type MultiHorizonForecastResponse,
  type MultiHorizonMetricsResponse,
  type MultiHorizonStatusResponse,
} from '../services/predictionService';
import type { ModelKey, PageId, PredictionResult, SymbolCode, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  modelKey: ModelKey;
  onNavigate: (p: PageId) => void;
}

const fmtPrice = (v: number) =>
  v >= 1000
    ? `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    : `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 })}`;

const fmtLocalTime = (iso?: string | null) => {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
};

const fmtLocalDateTime = (iso?: string | null) => {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString([], {
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
};

const extractErrorMessage = (err: any): string => {
  const detail = err?.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (detail && typeof detail === 'object' && detail.message) return detail.message;
  return err?.message || 'Request failed';
};

export const AIPredictionPage: React.FC<Props> = ({
  symbol,
  timeframe,
  modelKey,
  onNavigate,
}) => {
  // Existing next-candle (15m / 1h / 4h / 1d) state
  const [pred, setPred] = useState<PredictionResult | null>(null);
  const [history, setHistory] = useState<PredictionResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Dedicated 1-minute Multi-Horizon (5m / 15m / 30m) state
  const [mhForecast, setMhForecast] = useState<MultiHorizonForecastResponse | null>(null);
  const [mhStatus, setMhStatus] = useState<MultiHorizonStatusResponse | null>(null);
  const [mhMetrics, setMhMetrics] = useState<MultiHorizonMetricsResponse | null>(null);
  const [mhLoading, setMhLoading] = useState(false);
  const [mhError, setMhError] = useState<string | null>(null);

  const pollTimer = useRef<number | null>(null);

  const loadHistory = async () => {
    try {
      const h = await PredictionAPI.history(symbol, timeframe, 30);
      setHistory(h.history || []);
    } catch {
      // ignore
    }
  };

  const refreshMultiHorizonMeta = async () => {
    try {
      const st = await fetchMultiHorizonStatus(symbol);
      setMhStatus(st);
      if (st.model_available) {
        try {
          const m = await fetchMultiHorizonMetrics(symbol);
          setMhMetrics(m);
        } catch {
          setMhMetrics(null);
        }
      } else {
        setMhMetrics(null);
      }
      if (!st.is_training && pollTimer.current) {
        clearInterval(pollTimer.current);
        pollTimer.current = null;
        if (st.model_available) {
          runMultiHorizonOnly();
        }
      }
    } catch {
      // ignore
    }
  };

  const runMultiHorizonOnly = async () => {
    setMhLoading(true);
    setMhError(null);
    try {
      const res = await fetchMultiHorizonPrediction(symbol);
      setMhForecast(res);
      await refreshMultiHorizonMeta();
    } catch (err: any) {
      // Preserve last successful forecast when a new request fails
      setMhError(extractErrorMessage(err));
      await refreshMultiHorizonMeta();
    } finally {
      setMhLoading(false);
    }
  };

  const handleTrainMultiHorizon = async () => {
    setMhError(null);
    try {
      await startMultiHorizonTraining({
        symbol,
        candles: 2500,
        epochs: 50,
        batch_size: 32,
        run_walk_forward: true,
      });
      await refreshMultiHorizonMeta();
      if (!pollTimer.current) {
        pollTimer.current = window.setInterval(refreshMultiHorizonMeta, 2500);
      }
    } catch (err: any) {
      setMhError(extractErrorMessage(err));
    }
  };

  const runNextPeriodForecast = async () => {
    setLoading(true);
    setError(null);
    setMhLoading(true);
    setMhError(null);

    const [singleRes, mhRes] = await Promise.allSettled([
      PredictionAPI.run(symbol, timeframe, modelKey),
      fetchMultiHorizonPrediction(symbol),
    ]);

    if (singleRes.status === 'fulfilled') {
      setPred(singleRes.value);
      loadHistory();
    } else {
      setPred(null);
      setError(extractErrorMessage(singleRes.reason));
    }

    if (mhRes.status === 'fulfilled') {
      setMhForecast(mhRes.value);
    } else {
      // Preserve last successful multi-horizon forecast for same symbol if request fails
      setMhError(extractErrorMessage(mhRes.reason));
    }

    await refreshMultiHorizonMeta();
    setLoading(false);
    setMhLoading(false);
  };

  useEffect(() => {
    // Clear stale cross-symbol forecast when switching coins
    setMhForecast((prev) => (prev && prev.symbol === symbol ? prev : null));
    setMhError(null);

    // Load latest persisted multi-horizon forecast if available, then trigger fresh forecasts
    fetchLatestMultiHorizonPrediction(symbol)
      .then((cached) => setMhForecast(cached))
      .catch(() => {});

    runNextPeriodForecast();

    return () => {
      if (pollTimer.current) {
        clearInterval(pollTimer.current);
        pollTimer.current = null;
      }
    };
  }, [symbol, timeframe, modelKey]);

  // Build Actual vs Predicted chart + Future 5m / 15m / 30m Forecast Points
  const histPoints = (pred?.actual_vs_predicted || []).map((pt) => ({
    time: new Date(pt.open_time).toISOString().slice(5, 16).replace('T', ' '),
    Actual: pt.actual_price,
    Predicted: pt.predicted_price,
    ForecastLine: null as number | null,
    Point5m: null as number | null,
    Point15m: null as number | null,
    Point30m: null as number | null,
  }));

  const chartData = [...histPoints];
  const anchorLabel = chartData.length > 0 ? chartData[chartData.length - 1].time : null;

  if (mhForecast && mhForecast.symbol === symbol) {
    // Anchor connecting line to last observed point or reference price
    if (chartData.length > 0) {
      chartData[chartData.length - 1] = {
        ...chartData[chartData.length - 1],
        ForecastLine: mhForecast.reference_price,
      };
    } else if (mhForecast.recent_1m_prices && mhForecast.recent_1m_prices.length > 0) {
      for (const p of mhForecast.recent_1m_prices) {
        chartData.push({
          time: fmtLocalTime(p.timestamp),
          Actual: p.actual_price,
          Predicted: null as any,
          ForecastLine: null,
          Point5m: null,
          Point15m: null,
          Point30m: null,
        });
      }
      chartData[chartData.length - 1].ForecastLine = mhForecast.reference_price;
    }

    const f5 = mhForecast.forecasts['5m'];
    const f15 = mhForecast.forecasts['15m'];
    const f30 = mhForecast.forecasts['30m'];

    chartData.push(
      {
        time: `+5m (${fmtLocalTime(f5.target_timestamp)})`,
        Actual: null as any,
        Predicted: null as any,
        ForecastLine: f5.predicted_price,
        Point5m: f5.predicted_price,
        Point15m: null,
        Point30m: null,
      },
      {
        time: `+15m (${fmtLocalTime(f15.target_timestamp)})`,
        Actual: null as any,
        Predicted: null as any,
        ForecastLine: f15.predicted_price,
        Point5m: null,
        Point15m: f15.predicted_price,
        Point30m: null,
      },
      {
        time: `+30m (${fmtLocalTime(f30.target_timestamp)})`,
        Actual: null as any,
        Predicted: null as any,
        ForecastLine: f30.predicted_price,
        Point5m: null,
        Point15m: null,
        Point30m: f30.predicted_price,
      }
    );
  }

  const horizonCards: Array<{ key: '5m' | '15m' | '30m'; title: string; badge: string }> = [
    { key: '5m', title: 'Next 5 Minutes', badge: '+5m' },
    { key: '15m', title: 'Next 15 Minutes', badge: '+15m' },
    { key: '30m', title: 'Next 30 Minutes', badge: '+30m' },
  ];

  const renderDirectionBadge = (forecast: HorizonForecast) => {
    if (forecast.direction === 'BULLISH') {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-semibold bg-emerald-500/15 text-emerald-400 border border-emerald-500/40">
          <ArrowUpRight className="w-3.5 h-3.5" />
          BULLISH
        </span>
      );
    }
    if (forecast.direction === 'BEARISH') {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-semibold bg-rose-500/15 text-rose-400 border border-rose-500/40">
          <ArrowDownRight className="w-3.5 h-3.5" />
          BEARISH
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-semibold bg-slate-700/60 text-slate-300 border border-slate-600">
        <Minus className="w-3.5 h-3.5" />
        NEUTRAL
      </span>
    );
  };

  const forecastStatusLabel = mhStatus?.is_training
    ? `TRAINING (${mhStatus.epoch}/${mhStatus.total_epochs})`
    : mhLoading
    ? 'LOADING'
    : mhError && !mhForecast
    ? 'ERROR'
    : mhForecast
    ? `${mhForecast.model_status} • ${mhForecast.data_status}`
    : mhStatus?.status || 'IDLE';

  const forecastStatusVariant = mhStatus?.is_training
    ? 'info'
    : mhError && !mhForecast
    ? 'bear'
    : mhForecast?.data_status === 'LIVE'
    ? 'bull'
    : mhForecast
    ? 'warn'
    : 'neutral';

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">AI Price Movement Prediction</h1>
          <p className="text-xs text-slate-400">
            Completed-candle forecasting: P̂(t+h) = P(t) × exp(r̂) • Dedicated 1m multi-horizon & {timeframe} single-step models
          </p>
        </div>
        <button
          onClick={runNextPeriodForecast}
          disabled={loading || mhLoading}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-xs font-semibold text-white transition-colors shadow-lg shadow-cyan-950/50"
        >
          {loading || mhLoading ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Play className="w-3.5 h-3.5" />
          )}
          {loading || mhLoading ? 'Running Forecast...' : 'Run Next-Period Forecast'}
        </button>
      </div>

      {/* Existing Selected Timeframe Next-Candle Error */}
      {error && (
        <div className="terminal-card border-amber-500/40 bg-amber-500/5 p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 text-amber-300 text-sm">
            <AlertTriangle className="w-5 h-5 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            onClick={() => onNavigate('modellab')}
            className="px-3 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 text-xs font-semibold text-amber-200"
          >
            Go to Model Lab to Train
          </button>
        </div>
      )}

      {/* Existing Selected Timeframe Next-Candle Summary Cards */}
      {pred && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <MetricCard
            label={`Current Closed Price (${timeframe})`}
            value={fmtPrice(pred.current_price)}
            sublabel={`${pred.symbol} (${pred.timeframe}) • Completed Candle`}
            icon={<Brain className="w-4 h-4" />}
          />
          <MetricCard
            label={`Predicted Next-Candle (${timeframe})`}
            value={fmtPrice(pred.predicted_price)}
            sublabel={`Log return: ${(pred.predicted_log_return * 100).toFixed(4)}%`}
            accent={pred.expected_pct_change >= 0 ? 'bull' : 'bear'}
          />
          <MetricCard
            label={`Expected ${timeframe} Movement`}
            value={`${pred.expected_pct_change >= 0 ? '+' : ''}${pred.expected_pct_change.toFixed(3)}%`}
            sublabel={`Model: ${pred.model_name || pred.model_key}`}
            accent={pred.expected_pct_change >= 0 ? 'bull' : 'bear'}
          />
          <MetricCard
            label="Regime Dispersion Index"
            value={`${pred.confidence.toFixed(1)} / 100`}
            sublabel={`Softmax Max: ${(Math.max(pred.bullish_prob, pred.bearish_prob, pred.sideways_prob) * 100).toFixed(1)}% (${pred.regime})`}
            accent="cyan"
          />
        </div>
      )}

      {/* ================================================================ */}
      {/* MULTI-HORIZON PRICE PREDICTION (Directly ABOVE Calibration Note) */}
      {/* ================================================================ */}
      <div className="terminal-card border-cyan-500/40 p-5 space-y-4 shadow-lg shadow-cyan-950/20">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-3.5">
          <div>
            <div className="flex items-center gap-2.5">
              <h2 className="text-sm font-bold tracking-wider uppercase text-cyan-300">
                MULTI-HORIZON PRICE PREDICTION
              </h2>
              <StatusBadge text={forecastStatusLabel} variant={forecastStatusVariant} />
            </div>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 mt-1.5 text-[11px] text-slate-400 mono-num">
              <span>
                Model: <strong className="text-slate-200">{mhForecast?.model || 'Hybrid Transformer-LSTM Multi-Horizon'}</strong>
              </span>
              <span>
                Asset: <strong className="text-cyan-300">{symbol}</strong>
              </span>
              <span>
                Market TF: <strong className="text-slate-200">{timeframe}</strong> (1m Multi-Horizon Engine)
              </span>
              <span className="inline-flex items-center gap-1">
                <Clock className="w-3 h-3 text-slate-500" />
                Last Updated: <strong className="text-slate-200">{fmtLocalDateTime(mhForecast?.forecast_generated_at)}</strong>
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {mhStatus && !mhStatus.model_available && !mhStatus.is_training && (
              <button
                onClick={handleTrainMultiHorizon}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white transition-colors"
              >
                <Cpu className="w-3.5 h-3.5" />
                Train 1m Model ({symbol})
              </button>
            )}
            <button
              onClick={runMultiHorizonOnly}
              disabled={mhLoading || mhStatus?.is_training}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-cyan-500/40 text-xs font-medium text-cyan-200 transition-colors"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${mhLoading ? 'animate-spin' : ''}`} />
              Refresh 5m/15m/30m
            </button>
          </div>
        </div>

        {/* Live Training Progress Bar (if 1m model is currently training) */}
        {mhStatus?.is_training && (
          <div className="rounded-lg bg-cyan-950/30 border border-cyan-500/30 p-3 space-y-2 text-xs">
            <div className="flex items-center justify-between mono-num text-cyan-200">
              <span className="flex items-center gap-2">
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                {mhStatus.message}
              </span>
              <span>{mhStatus.progress_pct}%</span>
            </div>
            <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all"
                style={{ width: `${mhStatus.progress_pct}%` }}
              />
            </div>
          </div>
        )}

        {/* Error Alert (preserves last successful cards below if present) */}
        {mhError && (
          <div className="rounded-lg bg-rose-500/10 border border-rose-500/40 px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs text-rose-200">
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
              <span>
                <strong>Forecast Error:</strong> {mhError}
                {mhForecast ? ' (Showing last successful forecast below.)' : ''}
              </span>
            </div>
            {mhStatus && !mhStatus.model_available && !mhStatus.is_training && (
              <button
                onClick={handleTrainMultiHorizon}
                className="px-3 py-1 rounded bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 font-semibold text-rose-100"
              >
                Train 1m Multi-Horizon Model Now
              </button>
            )}
          </div>
        )}

        {/* Reference Candle Context */}
        {mhForecast && (
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs bg-slate-900/80 border border-slate-800 rounded-lg px-3.5 py-2 mono-num">
            <span className="text-slate-400">
              Reference Closed 1m Candle Price:{' '}
              <strong className="text-white">{fmtPrice(mhForecast.reference_price)}</strong>
            </span>
            <span className="text-slate-400">
              Reference Close (Local):{' '}
              <strong className="text-slate-200">{fmtLocalDateTime(mhForecast.reference_timestamp)}</strong>
            </span>
          </div>
        )}

        {/* Three Horizon Prediction Cards */}
        {mhLoading && !mhForecast ? (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {horizonCards.map((c) => (
              <div
                key={c.key}
                className="rounded-xl border border-cyan-500/25 bg-[#080e1d] p-5 space-y-3 animate-pulse"
              >
                <div className="flex justify-between">
                  <div className="h-4 w-28 bg-slate-800 rounded" />
                  <div className="h-5 w-16 bg-slate-800 rounded" />
                </div>
                <div className="h-8 w-36 bg-slate-800 rounded" />
                <div className="h-4 w-40 bg-slate-800 rounded" />
              </div>
            ))}
          </div>
        ) : mhForecast ? (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {horizonCards.map(({ key, title, badge }) => {
              const item = mhForecast.forecasts[key];
              const isPos = item.direction === 'BULLISH';
              const isNeg = item.direction === 'BEARISH';
              const borderClass = isPos
                ? 'border-emerald-500/40 hover:border-emerald-400/70'
                : isNeg
                ? 'border-rose-500/40 hover:border-rose-400/70'
                : 'border-slate-700 hover:border-slate-600';
              const valueClass = isPos
                ? 'text-emerald-400'
                : isNeg
                ? 'text-rose-400'
                : 'text-slate-300';

              const testM = mhMetrics?.test?.[key];

              return (
                <div
                  key={key}
                  className={`rounded-xl bg-[#080e1d] border ${borderClass} p-5 flex flex-col justify-between gap-3 transition-all relative overflow-hidden`}
                >
                  {mhLoading && (
                    <div className="absolute top-2.5 right-2.5">
                      <Loader2 className="w-3.5 h-3.5 text-cyan-400 animate-spin" />
                    </div>
                  )}

                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xs font-bold uppercase tracking-wider text-slate-300">
                        {title}
                      </div>
                      <div className="text-[11px] text-slate-500 mono-num">
                        Horizon {badge} • {symbol}
                      </div>
                    </div>
                    {renderDirectionBadge(item)}
                  </div>

                  <div>
                    <div className="text-2xl font-bold mono-num text-white">
                      {fmtPrice(item.predicted_price)}
                    </div>
                    <div className={`text-sm font-semibold mono-num mt-0.5 ${valueClass}`}>
                      {item.expected_change_percent >= 0 ? '+' : ''}
                      {item.expected_change_percent.toFixed(4)}%
                      <span className="text-[11px] text-slate-500 font-normal ml-2">
                        (r̂ = {(item.predicted_log_return * 100).toFixed(4)}%)
                      </span>
                    </div>
                  </div>

                  <div className="pt-2.5 border-t border-slate-800/80 space-y-1 text-[11px] mono-num">
                    <div className="flex items-center justify-between text-slate-400">
                      <span>Forecast Timestamp</span>
                      <span className="text-cyan-300 font-medium">
                        {fmtLocalTime(item.target_timestamp)}
                      </span>
                    </div>
                    {testM && (
                      <div className="flex items-center justify-between text-slate-500">
                        <span>Out-of-Sample Test</span>
                        <span>
                          RMSE ${testM.rmse.toFixed(1)} | DA {testM.directional_accuracy}%
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="rounded-xl border border-slate-800 bg-[#080e1d] p-6 text-center text-xs text-slate-400">
            No multi-horizon 1-minute forecast available for {symbol}. Train the 1-minute multi-horizon model to generate real 5m, 15m, and 30m predictions.
          </div>
        )}
      </div>

      {/* ================================================================ */}
      {/* CALIBRATION NOTE (Directly BELOW Multi-Horizon Prediction Panel) */}
      {/* ================================================================ */}
      {pred && (
        <div className="text-xs text-slate-300 bg-slate-900/80 border border-slate-800 rounded-lg px-4 py-3 space-y-2">
          <div className="font-semibold text-slate-100 uppercase tracking-wider text-[11px]">
            Calibration Note — Signal Decomposition
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-[11px]">
            <div className="bg-[#080e1d] border border-slate-800/80 rounded px-3 py-2">
              <div className="text-slate-400 mb-0.5">1. Return Magnitude ({timeframe})</div>
              <div className="mono-num text-slate-100 font-semibold">
                {pred.expected_pct_change >= 0 ? '+' : ''}
                {pred.expected_pct_change.toFixed(4)}% (log-ret {(pred.predicted_log_return * 100).toFixed(4)}%)
              </div>
            </div>
            <div className="bg-[#080e1d] border border-slate-800/80 rounded px-3 py-2">
              <div className="text-slate-400 mb-0.5">2. Entropy-Based Signal Dispersion (Not Calibrated Probability)</div>
              <div className="mono-num text-cyan-300 font-semibold">
                Dispersion Index: {pred.confidence.toFixed(1)} / 100
              </div>
            </div>
            <div className="bg-[#080e1d] border border-slate-800/80 rounded px-3 py-2">
              <div className="text-slate-400 mb-0.5">3. Softmax Market-Regime Probabilities</div>
              <div className="mono-num flex flex-wrap gap-x-2.5">
                <span className="text-emerald-400">Bullish {(pred.bullish_prob * 100).toFixed(1)}%</span>
                <span className="text-amber-300">Sideways {(pred.sideways_prob * 100).toFixed(1)}%</span>
                <span className="text-rose-400">Bearish {(pred.bearish_prob * 100).toFixed(1)}%</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ================================================================ */}
      {/* EXTENDED ACTUAL VS PREDICTED CHART + FUTURE 5m/15m/30m POINTS   */}
      {/* ================================================================ */}
      {chartData.length > 0 && (
        <SectionCard
          title="Actual vs Predicted Price Trajectory + Future 5m / 15m / 30m Forecasts"
          subtitle="Solid white: observed historical price • Dashed cyan: out-of-sample model predictions • Dashed amber + distinct markers: future 5m, 15m, and 30m forecasts"
        >
          <div className="h-[360px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={24} />
                <YAxis
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  domain={['auto', 'auto']}
                  tickFormatter={(v) => `$${Number(v).toLocaleString()}`}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }}
                />
                <Legend />
                {anchorLabel && mhForecast && (
                  <ReferenceLine
                    x={anchorLabel}
                    stroke="#475569"
                    strokeDasharray="4 4"
                    label={{ value: 'Now', fill: '#94a3b8', fontSize: 10, position: 'top' }}
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="Actual"
                  name="Historical Actual Price"
                  stroke="#e2e8f0"
                  strokeWidth={2}
                  dot={false}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="Predicted"
                  name={`Out-of-Sample Model (${timeframe})`}
                  stroke="#38bdf8"
                  strokeWidth={1.8}
                  strokeDasharray="4 3"
                  dot={false}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="ForecastLine"
                  name="Future Forecast Path (5m→30m)"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  strokeDasharray="5 4"
                  dot={false}
                  connectNulls
                />
                <Line
                  type="monotone"
                  dataKey="Point5m"
                  name="5m Forecast"
                  stroke="#10b981"
                  strokeWidth={0}
                  dot={{ r: 6, fill: '#10b981', stroke: '#064e3b', strokeWidth: 2 }}
                  activeDot={{ r: 8 }}
                />
                <Line
                  type="monotone"
                  dataKey="Point15m"
                  name="15m Forecast"
                  stroke="#f59e0b"
                  strokeWidth={0}
                  dot={{ r: 6, fill: '#f59e0b', stroke: '#78350f', strokeWidth: 2 }}
                  activeDot={{ r: 8 }}
                />
                <Line
                  type="monotone"
                  dataKey="Point30m"
                  name="30m Forecast"
                  stroke="#a855f7"
                  strokeWidth={0}
                  dot={{ r: 6, fill: '#a855f7', stroke: '#3b0764', strokeWidth: 2 }}
                  activeDot={{ r: 8 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      )}

      {/* Out-of-Sample Multi-Horizon Evaluation Metrics Table */}
      {mhMetrics && (
        <SectionCard
          title={`Multi-Horizon Model Out-of-Sample Evaluation (${mhMetrics.symbol} • 1m)`}
          subtitle={`Trained ${fmtLocalDateTime(mhMetrics.trained_at)} on ${mhMetrics.device.toUpperCase()} • Chronological validation, blind test, and expanding walk-forward metrics`}
        >
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-slate-400 border-b border-slate-800 uppercase">
                <tr>
                  <th className="py-2 pr-3">Horizon</th>
                  <th className="py-2 pr-3 text-right">Val MAE ($)</th>
                  <th className="py-2 pr-3 text-right">Val RMSE ($)</th>
                  <th className="py-2 pr-3 text-right">Val DA (%)</th>
                  <th className="py-2 pr-3 text-right">Test MAE ($)</th>
                  <th className="py-2 pr-3 text-right">Test RMSE ($)</th>
                  <th className="py-2 pr-3 text-right">Test DA (%)</th>
                  <th className="py-2 text-right">Walk-Forward DA (%)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 mono-num">
                {(['5m', '15m', '30m'] as const).map((h) => {
                  const v = mhMetrics.validation?.[h];
                  const t = mhMetrics.test?.[h];
                  const wf = mhMetrics.walk_forward?.aggregate?.[h];
                  return (
                    <tr key={h} className="hover:bg-slate-800/30">
                      <td className="py-2 pr-3 font-semibold text-cyan-300">{h}</td>
                      <td className="py-2 pr-3 text-right text-slate-300">${v?.mae?.toFixed(2) ?? '—'}</td>
                      <td className="py-2 pr-3 text-right text-slate-300">${v?.rmse?.toFixed(2) ?? '—'}</td>
                      <td className="py-2 pr-3 text-right text-slate-300">{v?.directional_accuracy?.toFixed(2) ?? '—'}%</td>
                      <td className="py-2 pr-3 text-right text-white font-semibold">${t?.mae?.toFixed(2) ?? '—'}</td>
                      <td className="py-2 pr-3 text-right text-white font-semibold">${t?.rmse?.toFixed(2) ?? '—'}</td>
                      <td className="py-2 pr-3 text-right text-emerald-400 font-semibold">
                        {t?.directional_accuracy?.toFixed(2) ?? '—'}%
                      </td>
                      <td className="py-2 text-right text-purple-300">
                        {wf?.directional_accuracy != null ? `${wf.directional_accuracy.toFixed(2)}%` : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}

      {/* Existing Prediction History Table */}
      <SectionCard
        title="Prediction History"
        subtitle="Persisted model inference log stored in SQLite"
      >
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800 uppercase">
              <tr>
                <th className="py-2 pr-3">Time</th>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3 text-right">Current</th>
                <th className="py-2 pr-3 text-right">Predicted</th>
                <th className="py-2 pr-3 text-right">Change %</th>
                <th className="py-2 pr-3">Regime</th>
                <th className="py-2 pr-3 text-right">Dispersion</th>
                <th className="py-2 text-right">Signal</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 mono-num">
              {history.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-6 text-center text-slate-500">
                    No prediction history recorded yet.
                  </td>
                </tr>
              ) : (
                history.map((h) => (
                  <tr key={h.id} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 text-slate-400">
                      {h.created_at ? h.created_at.slice(0, 19).replace('T', ' ') : '—'}
                    </td>
                    <td className="py-2 pr-3 text-slate-200">{h.model_key}</td>
                    <td className="py-2 pr-3 text-right text-slate-300">${h.current_price.toLocaleString()}</td>
                    <td className="py-2 pr-3 text-right text-white font-semibold">${h.predicted_price.toLocaleString()}</td>
                    <td
                      className={`py-2 pr-3 text-right ${
                        h.expected_pct_change >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {h.expected_pct_change >= 0 ? '+' : ''}
                      {h.expected_pct_change.toFixed(3)}%
                    </td>
                    <td className="py-2 pr-3">
                      <StatusBadge
                        text={h.regime}
                        variant={h.regime === 'Bullish' ? 'bull' : h.regime === 'Bearish' ? 'bear' : 'neutral'}
                      />
                    </td>
                    <td className="py-2 pr-3 text-right text-cyan-300">{h.confidence.toFixed(1)}</td>
                    <td className="py-2 text-right">
                      <StatusBadge
                        text={h.signal}
                        variant={h.signal === 'BUY' ? 'bull' : h.signal === 'SELL' ? 'bear' : 'warn'}
                      />
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
};
