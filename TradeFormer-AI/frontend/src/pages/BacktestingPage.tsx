import React, { useEffect, useState } from 'react';
import { AlertTriangle, Play } from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MetricCard } from '../components/MetricCard';
import { SectionCard } from '../components/SectionCard';
import { StatusBadge } from '../components/StatusBadge';
import { BacktestAPI } from '../services/api';
import type { BacktestResult, ModelKey, PageId, SymbolCode, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  modelKey: ModelKey;
  onNavigate: (p: PageId) => void;
}

export const BacktestingPage: React.FC<Props> = ({
  symbol,
  timeframe,
  modelKey,
  onNavigate,
}) => {
  const [config, setConfig] = useState({
    initial_capital: 10000,
    fee_rate: 0.001,
    slippage_rate: 0.0005,
    position_size_pct: 20,
    out_of_sample_only: true,
  });
  const [result, setResult] = useState<BacktestResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    BacktestAPI.results(5)
      .then((res) => {
        if (res.results?.length > 0 && !result) {
          setResult(res.results[0]);
        }
      })
      .catch(() => {});
  }, []);

  const runBacktest = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await BacktestAPI.run({
        symbol,
        timeframe,
        model_key: modelKey,
        ...config,
      });
      setResult(res);
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Backtest failed');
    } finally {
      setLoading(false);
    }
  };

  const eqData = (result?.equity_curve || []).map((pt) => ({
    time: new Date(pt.open_time).toISOString().slice(5, 16).replace('T', ' '),
    Equity: pt.equity,
    Drawdown: -pt.drawdown_pct,
  }));

  const m = result?.metrics;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-white">Historical Strategy Backtesting</h1>
        <p className="text-xs text-slate-400">
          Chronological out-of-sample simulation with realistic fees, slippage, ATR stop-loss/take-profit, and risk sizing
        </p>
      </div>

      {/* Backtest Controls */}
      <SectionCard title="Backtest Configuration">
        <div className="grid grid-cols-2 md:grid-cols-6 gap-3 items-end text-xs">
          <label className="space-y-1">
            <span className="text-slate-400">Initial Capital ($)</span>
            <input
              type="number"
              value={config.initial_capital}
              onChange={(e) => setConfig({ ...config, initial_capital: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Fee Rate (e.g. 0.001)</span>
            <input
              type="number"
              step="0.0005"
              value={config.fee_rate}
              onChange={(e) => setConfig({ ...config, fee_rate: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Slippage Rate</span>
            <input
              type="number"
              step="0.0002"
              value={config.slippage_rate}
              onChange={(e) => setConfig({ ...config, slippage_rate: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Max Position (%)</span>
            <input
              type="number"
              value={config.position_size_pct}
              onChange={(e) => setConfig({ ...config, position_size_pct: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
            />
          </label>
          <label className="flex items-center gap-2 pb-2 text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={config.out_of_sample_only}
              onChange={(e) => setConfig({ ...config, out_of_sample_only: e.target.checked })}
            />
            Out-of-Sample Only
          </label>
          <button
            onClick={runBacktest}
            disabled={loading}
            className="flex items-center justify-center gap-2 py-2 px-4 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 font-semibold text-white"
          >
            <Play className="w-3.5 h-3.5" />
            {loading ? 'Running...' : 'Run Backtest'}
          </button>
        </div>
      </SectionCard>

      {error && (
        <div className="terminal-card border-amber-500/40 p-4 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-amber-300 text-sm">
            <AlertTriangle className="w-5 h-5" />
            <span>{error}</span>
          </div>
          <button
            onClick={() => onNavigate('modellab')}
            className="px-3 py-1.5 rounded-lg bg-cyan-600 text-xs font-semibold text-white"
          >
            Train Model First
          </button>
        </div>
      )}

      {m && result && (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            <MetricCard
              label="Total Return"
              value={`${m.total_return_pct >= 0 ? '+' : ''}${m.total_return_pct.toFixed(2)}%`}
              sublabel={`Buy & Hold: ${m.buy_and_hold_return_pct >= 0 ? '+' : ''}${m.buy_and_hold_return_pct.toFixed(2)}%`}
              accent={m.total_return_pct >= 0 ? 'bull' : 'bear'}
            />
            <MetricCard
              label="Net Profit"
              value={`${m.net_profit >= 0 ? '+' : ''}$${m.net_profit.toLocaleString()}`}
              sublabel={`Final Equity: $${m.final_equity.toLocaleString()}`}
              accent={m.net_profit >= 0 ? 'bull' : 'bear'}
            />
            <MetricCard
              label="Sharpe / Sortino"
              value={`${m.sharpe_ratio.toFixed(2)} / ${m.sortino_ratio.toFixed(2)}`}
              sublabel="Annualized risk-adjusted"
              accent="cyan"
            />
            <MetricCard
              label="Max Drawdown"
              value={`-${m.max_drawdown_pct.toFixed(2)}%`}
              sublabel={`${m.test_candles} test candles`}
              accent="bear"
            />
            <MetricCard
              label="Win Rate / PF"
              value={`${m.win_rate_pct.toFixed(1)}% / ${m.profit_factor.toFixed(2)}`}
              sublabel={`${m.num_trades} trades (avg ${m.avg_trade_return_pct.toFixed(2)}%)`}
            />
          </div>

          <SectionCard
            title={`Equity Curve — ${result.symbol} (${result.timeframe}) • ${result.model_key}`}
            subtitle="Mark-to-market simulated portfolio value after fees & slippage"
          >
            <div className="h-[320px]">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={eqData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={30} />
                  <YAxis
                    stroke="#64748b"
                    tick={{ fontSize: 11 }}
                    domain={['auto', 'auto']}
                    tickFormatter={(v) => `$${Number(v).toLocaleString()}`}
                  />
                  <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                  <Area type="monotone" dataKey="Equity" stroke="#10b981" fill="#10b981" fillOpacity={0.2} strokeWidth={2} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </SectionCard>

          <SectionCard title="Individual Executed Paper Trades" subtitle={`${result.trades.length} completed round-trip trades`}>
            <div className="overflow-x-auto max-h-[360px]">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800 uppercase sticky top-0 bg-[#0b1222]">
                  <tr>
                    <th className="py-2 pr-3">Side</th>
                    <th className="py-2 pr-3">Entry Time</th>
                    <th className="py-2 pr-3">Exit Time</th>
                    <th className="py-2 pr-3 text-right">Entry Price</th>
                    <th className="py-2 pr-3 text-right">Exit Price</th>
                    <th className="py-2 pr-3 text-right">PnL ($)</th>
                    <th className="py-2 pr-3 text-right">Return %</th>
                    <th className="py-2">Exit Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 mono-num">
                  {result.trades.length === 0 ? (
                    <tr>
                      <td colSpan={8} className="py-6 text-center text-slate-500">
                        No trades triggered under current signal thresholds.
                      </td>
                    </tr>
                  ) : (
                    result.trades.map((tr, i) => (
                      <tr key={i} className="hover:bg-slate-800/30">
                        <td className="py-2 pr-3">
                          <StatusBadge text={tr.side} variant={tr.side === 'LONG' ? 'bull' : 'bear'} />
                        </td>
                        <td className="py-2 pr-3 text-slate-400">
                          {new Date(tr.entry_time).toISOString().slice(0, 16).replace('T', ' ')}
                        </td>
                        <td className="py-2 pr-3 text-slate-400">
                          {new Date(tr.exit_time).toISOString().slice(0, 16).replace('T', ' ')}
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-200">${tr.entry_price.toLocaleString()}</td>
                        <td className="py-2 pr-3 text-right text-slate-200">${tr.exit_price.toLocaleString()}</td>
                        <td className={`py-2 pr-3 text-right font-semibold ${tr.pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {tr.pnl >= 0 ? '+' : ''}${tr.pnl.toFixed(2)}
                        </td>
                        <td className={`py-2 pr-3 text-right ${tr.return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {tr.return_pct >= 0 ? '+' : ''}{tr.return_pct.toFixed(2)}%
                        </td>
                        <td className="py-2 text-slate-400">{tr.exit_reason}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </SectionCard>
        </>
      )}
    </div>
  );
};
