import React, { useEffect, useState } from 'react';
import { AlertTriangle, Play, ShieldCheck } from 'lucide-react';
import { MetricCard } from '../components/MetricCard';
import { SectionCard } from '../components/SectionCard';
import { StatusBadge } from '../components/StatusBadge';
import { PredictionAPI } from '../services/api';
import type { ModelKey, PageId, PredictionResult, SymbolCode, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  modelKey: ModelKey;
  onNavigate: (p: PageId) => void;
}

export const TradingSignalsPage: React.FC<Props> = ({
  symbol,
  timeframe,
  modelKey,
  onNavigate,
}) => {
  const [signalData, setSignalData] = useState<PredictionResult | null>(null);
  const [history, setHistory] = useState<PredictionResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshSignal = async () => {
    setLoading(true);
    setError(null);
    try {
      const [res, hist] = await Promise.all([
        PredictionAPI.run(symbol, timeframe, modelKey),
        PredictionAPI.history(symbol, timeframe, 40),
      ]);
      setSignalData(res);
      setHistory(hist.history || []);
    } catch (err: any) {
      setSignalData(null);
      setError(err?.response?.data?.detail || err?.message || 'Signal generation failed');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refreshSignal();
  }, [symbol, timeframe, modelKey]);

  const sigVariant =
    signalData?.signal === 'BUY' ? 'bull' : signalData?.signal === 'SELL' ? 'bear' : 'warn';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Risk-Aware AI Trading Signals</h1>
          <p className="text-xs text-slate-400">
            Rule-based decision engine combining predicted return, Softmax regime probability, and risk constraints
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge text="PAPER TRADING ONLY" variant="warn" />
          <button
            onClick={refreshSignal}
            disabled={loading}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-xs font-semibold text-white"
          >
            <Play className="w-3.5 h-3.5" />
            {loading ? 'Evaluating...' : 'Generate Signal'}
          </button>
        </div>
      </div>

      {error && (
        <div className="terminal-card border-amber-500/40 p-5 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 text-amber-300 text-sm">
            <AlertTriangle className="w-5 h-5" />
            <span>{error}</span>
          </div>
          <button
            onClick={() => onNavigate('modellab')}
            className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white"
          >
            Train in Model Lab
          </button>
        </div>
      )}

      {signalData && (
        <>
          <div className="terminal-card p-6 border-slate-700/80 flex flex-col md:flex-row items-start md:items-center justify-between gap-5">
            <div className="space-y-2">
              <div className="text-xs uppercase tracking-widest text-slate-400">
                Active Paper Signal — {signalData.symbol} ({signalData.timeframe})
              </div>
              <div className="flex items-center gap-3">
                <span
                  className={`text-4xl font-extrabold tracking-tight ${
                    signalData.signal === 'BUY'
                      ? 'text-emerald-400'
                      : signalData.signal === 'SELL'
                      ? 'text-rose-400'
                      : 'text-amber-400'
                  }`}
                >
                  {signalData.signal}
                </span>
                <StatusBadge text={`Regime: ${signalData.regime}`} variant={sigVariant} />
                <StatusBadge
                  text={`Risk: ${signalData.risk_level || ''} (${signalData.risk_score.toFixed(1)}/100)`}
                  variant={signalData.risk_score < 40 ? 'bull' : signalData.risk_score < 68 ? 'warn' : 'bear'}
                />
              </div>
              <p className="text-xs text-slate-300 max-w-2xl">{signalData.rationale}</p>
            </div>
            <div className="flex items-center gap-2 text-xs text-emerald-300 bg-emerald-500/10 border border-emerald-500/30 rounded-lg px-3.5 py-2">
              <ShieldCheck className="w-4 h-4 shrink-0" />
              <span>Simulated paper execution only — no live orders are ever transmitted.</span>
            </div>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
            <MetricCard
              label="Entry Price"
              value={`$${signalData.entry_price.toLocaleString()}`}
              sublabel="Completed candle close"
            />
            <MetricCard
              label="Stop-Loss (ATR)"
              value={`$${signalData.stop_loss.toLocaleString()}`}
              sublabel="Risk-capped exit"
              accent="bear"
            />
            <MetricCard
              label="Take-Profit (ATR)"
              value={`$${signalData.take_profit.toLocaleString()}`}
              sublabel={`R:R = ${signalData.risk_reward_ratio ?? '—'}x`}
              accent="bull"
            />
            <MetricCard
              label="Predicted Return"
              value={`${signalData.expected_pct_change >= 0 ? '+' : ''}${signalData.expected_pct_change.toFixed(3)}%`}
              sublabel={`Model: ${signalData.model_key}`}
              accent={signalData.expected_pct_change >= 0 ? 'bull' : 'bear'}
            />
            <MetricCard
              label="Position Sizing"
              value={`${signalData.position_size_pct.toFixed(2)}%`}
              sublabel="Volatility-adjusted equity"
              accent="cyan"
            />
          </div>
        </>
      )}

      <SectionCard title="Signal History Log" subtitle="Chronological audit trail of generated paper signals">
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800 uppercase">
              <tr>
                <th className="py-2 pr-3">Timestamp</th>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Signal</th>
                <th className="py-2 pr-3 text-right">Entry</th>
                <th className="py-2 pr-3 text-right">Stop-Loss</th>
                <th className="py-2 pr-3 text-right">Take-Profit</th>
                <th className="py-2 pr-3 text-right">Pred %</th>
                <th className="py-2 pr-3">Regime</th>
                <th className="py-2 text-right">Risk</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 mono-num">
              {history.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-6 text-center text-slate-500">
                    No signals generated yet.
                  </td>
                </tr>
              ) : (
                history.map((h) => (
                  <tr key={h.id} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 text-slate-400">
                      {h.created_at ? h.created_at.slice(0, 19).replace('T', ' ') : '—'}
                    </td>
                    <td className="py-2 pr-3 text-slate-300">{h.model_key}</td>
                    <td className="py-2 pr-3">
                      <StatusBadge
                        text={h.signal}
                        variant={h.signal === 'BUY' ? 'bull' : h.signal === 'SELL' ? 'bear' : 'warn'}
                      />
                    </td>
                    <td className="py-2 pr-3 text-right text-white">${h.entry_price.toLocaleString()}</td>
                    <td className="py-2 pr-3 text-right text-rose-400">${h.stop_loss.toLocaleString()}</td>
                    <td className="py-2 pr-3 text-right text-emerald-400">${h.take_profit.toLocaleString()}</td>
                    <td
                      className={`py-2 pr-3 text-right ${
                        h.expected_pct_change >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {h.expected_pct_change >= 0 ? '+' : ''}
                      {h.expected_pct_change.toFixed(3)}%
                    </td>
                    <td className="py-2 pr-3 text-slate-300">{h.regime}</td>
                    <td className="py-2 text-right text-slate-300">{h.risk_score.toFixed(1)}</td>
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
