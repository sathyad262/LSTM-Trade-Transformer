import React, { useEffect, useState } from 'react';
import { AlertTriangle } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MetricCard } from '../components/MetricCard';
import { SectionCard } from '../components/SectionCard';
import { StatusBadge } from '../components/StatusBadge';
import { AnalyticsAPI } from '../services/api';
import type { ModelKey, PageId, SymbolCode, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  modelKey: ModelKey;
  onNavigate: (p: PageId) => void;
}

const REGIME_COLORS: Record<string, string> = {
  Bullish: '#10b981',
  Sideways: '#f59e0b',
  Bearish: '#f43f5e',
};

export const MarketRegimePage: React.FC<Props> = ({ symbol, timeframe, modelKey, onNavigate }) => {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    AnalyticsAPI.regime(symbol, timeframe, modelKey)
      .then(setData)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [symbol, timeframe, modelKey]);

  if (loading) {
    return <div className="text-slate-400 text-sm">Loading market regime classification...</div>;
  }

  if (!data?.model_trained) {
    return (
      <div className="terminal-card border-amber-500/40 p-6 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 text-amber-300 text-sm">
          <AlertTriangle className="w-5 h-5" />
          <span>{data?.message || 'Train a model in Model Lab to classify market regimes.'}</span>
        </div>
        <button
          onClick={() => onNavigate('modellab')}
          className="px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white"
        >
          Open Model Lab
        </button>
      </div>
    );
  }

  const timeline = (data.history || []).map((h: any) => ({
    time: new Date(h.open_time).toISOString().slice(5, 16).replace('T', ' '),
    Bullish: Number((h.bullish_prob * 100).toFixed(1)),
    Sideways: Number((h.sideways_prob * 100).toFixed(1)),
    Bearish: Number((h.bearish_prob * 100).toFixed(1)),
    regime: h.regime,
  }));

  const currentVariant =
    data.current_regime === 'Bullish'
      ? 'bull'
      : data.current_regime === 'Bearish'
      ? 'bear'
      : 'warn';

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Market Regime Classification</h1>
          <p className="text-xs text-slate-400">
            Softmax 3-class regime head (Bullish / Sideways / Bearish) for {symbol} ({timeframe})
          </p>
        </div>
        <StatusBadge text={`CURRENT: ${data.current_regime.toUpperCase()}`} variant={currentVariant} />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Predicted Regime"
          value={data.current_regime}
          sublabel={`Model: ${modelKey}`}
          accent={data.current_regime === 'Bullish' ? 'bull' : data.current_regime === 'Bearish' ? 'bear' : 'warn'}
        />
        <MetricCard
          label="Bullish Probability"
          value={`${(data.bullish_prob * 100).toFixed(1)}%`}
          sublabel="Softmax P(Bullish)"
          accent="bull"
        />
        <MetricCard
          label="Sideways Probability"
          value={`${(data.sideways_prob * 100).toFixed(1)}%`}
          sublabel="Softmax P(Neutral Zone)"
          accent="warn"
        />
        <MetricCard
          label="Bearish Probability"
          value={`${(data.bearish_prob * 100).toFixed(1)}%`}
          sublabel="Softmax P(Bearish)"
          accent="bear"
        />
      </div>

      {/* Probability Bars */}
      <SectionCard title="Current Softmax Probability Distribution">
        <div className="space-y-3">
          {[
            { label: 'Bullish', pct: data.bullish_prob * 100, color: 'bg-emerald-500' },
            { label: 'Sideways', pct: data.sideways_prob * 100, color: 'bg-amber-500' },
            { label: 'Bearish', pct: data.bearish_prob * 100, color: 'bg-rose-500' },
          ].map((item) => (
            <div key={item.label} className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-slate-300 font-medium">{item.label}</span>
                <span className="mono-num text-slate-200">{item.pct.toFixed(2)}%</span>
              </div>
              <div className="w-full h-2.5 bg-slate-800 rounded-full overflow-hidden">
                <div className={`h-full ${item.color} rounded-full transition-all`} style={{ width: `${item.pct}%` }} />
              </div>
            </div>
          ))}
        </div>
      </SectionCard>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <SectionCard
          title="Historical Regime Probability Evolution"
          subtitle="Stacked Softmax probabilities across recent candles"
          className="lg:col-span-2"
        >
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={30} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                <Legend />
                <Area type="monotone" dataKey="Bullish" stackId="1" stroke="#10b981" fill="#10b981" fillOpacity={0.35} />
                <Area type="monotone" dataKey="Sideways" stackId="1" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.35} />
                <Area type="monotone" dataKey="Bearish" stackId="1" stroke="#f43f5e" fill="#f43f5e" fillOpacity={0.35} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard title="Regime Distribution" subtitle="Dominant regime count over recent window">
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.distribution || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="regime" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                <Bar dataKey="pct" name="Share (%)" radius={[6, 6, 0, 0]}>
                  {(data.distribution || []).map((entry: any) => (
                    <Cell key={entry.regime} fill={REGIME_COLORS[entry.regime] || '#38bdf8'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>
    </div>
  );
};
