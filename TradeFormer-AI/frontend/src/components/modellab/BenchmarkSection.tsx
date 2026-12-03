import React, { useState } from 'react';
import { Loader2, Play, Trophy } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { SectionCard } from '../SectionCard';
import { StatusBadge } from '../StatusBadge';
import type { ModelKey } from '../../types';

interface Props {
  leaderboard: any[];
  symbol: string;
  timeframe: string;
  jobActive: boolean;
  onRunBenchmark: (modelKeys: ModelKey[], epochs: number) => Promise<void>;
}

const ALL_KEYS: Array<{ key: ModelKey; label: string }> = [
  { key: 'lstm', label: 'LSTM' },
  { key: 'gru', label: 'GRU' },
  { key: 'transformer', label: 'Transformer' },
  { key: 'hybrid_lstm', label: 'Hybrid LSTM' },
  { key: 'hybrid_gru', label: 'Hybrid GRU' },
  { key: 'hybrid_three_stream', label: '3-Stream' },
];

export const BenchmarkSection: React.FC<Props> = ({
  leaderboard,
  symbol,
  timeframe,
  jobActive,
  onRunBenchmark,
}) => {
  const [selectedKeys, setSelectedKeys] = useState<ModelKey[]>([
    'lstm',
    'gru',
    'transformer',
    'hybrid_lstm',
    'hybrid_gru',
  ]);
  const [epochs, setEpochs] = useState(12);

  const toggleKey = (k: ModelKey) => {
    setSelectedKeys((prev) => (prev.includes(k) ? prev.filter((x) => x !== k) : [...prev, k]));
  };

  const chartData = leaderboard.map((r) => ({
    name: r.model_key.replace('_', ' '),
    'Test MDA %': r.test_mda,
    'Regime Acc %': r.test_regime_accuracy,
    'Regime F1 %': r.test_regime_f1,
  }));

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
          4. Model Benchmarking Leaderboard
        </h2>
        <p className="text-xs text-slate-400">
          Sequential multi-architecture out-of-sample benchmarking on identical chronological splits
        </p>
      </div>

      <SectionCard
        title={`Benchmark Suite — ${symbol} (${timeframe})`}
        subtitle="Select architectures to train & rank sequentially on blind test metrics"
        action={
          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-1.5 text-xs text-slate-400">
              Epochs:
              <input
                type="number"
                min={3}
                max={60}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-16 bg-slate-900 border border-slate-700 rounded px-2 py-1 mono-num text-white"
              />
            </label>
            <button
              onClick={() => onRunBenchmark(selectedKeys, epochs)}
              disabled={jobActive || selectedKeys.length === 0}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-xs font-semibold text-white"
            >
              {jobActive ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              Run Benchmark ({selectedKeys.length})
            </button>
          </div>
        }
      >
        <div className="flex flex-wrap gap-2 mb-5">
          {ALL_KEYS.map(({ key, label }) => {
            const on = selectedKeys.includes(key);
            return (
              <button
                key={key}
                onClick={() => toggleKey(key)}
                className={`px-2.5 py-1 rounded text-xs font-medium border transition-colors ${
                  on
                    ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50'
                    : 'bg-slate-900 text-slate-400 border-slate-700 hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            );
          })}
        </div>

        {leaderboard.length === 0 ? (
          <div className="py-8 text-center text-xs text-slate-500">
            No completed benchmark runs yet for {symbol} ({timeframe}). Click Run Benchmark above to train and rank models.
          </div>
        ) : (
          <div className="space-y-6">
            <div className="h-[260px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} unit="%" />
                  <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                  <Legend />
                  <Bar dataKey="Test MDA %" fill="#10b981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Regime Acc %" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Regime F1 %" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800 uppercase">
                  <tr>
                    <th className="py-2 pr-3">Rank</th>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Fusion</th>
                    <th className="py-2 pr-3 text-right">Test RMSE</th>
                    <th className="py-2 pr-3 text-right">Test MAE</th>
                    <th className="py-2 pr-3 text-right">R²</th>
                    <th className="py-2 pr-3 text-right">Test MDA</th>
                    <th className="py-2 pr-3 text-right">Regime Acc</th>
                    <th className="py-2 pr-3 text-right">F1</th>
                    <th className="py-2 text-right">Time / Dev</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 mono-num">
                  {leaderboard.map((row, idx) => (
                    <tr key={row.experiment_id} className="hover:bg-slate-800/30">
                      <td className="py-2 pr-3">
                        {idx === 0 ? (
                          <span className="inline-flex items-center gap-1 text-amber-400 font-bold">
                            <Trophy className="w-3.5 h-3.5" /> #1
                          </span>
                        ) : (
                          <span className="text-slate-400">#{idx + 1}</span>
                        )}
                      </td>
                      <td className="py-2 pr-3 font-semibold text-white">{row.model_name}</td>
                      <td className="py-2 pr-3">
                        <StatusBadge
                          text={row.fusion}
                          variant={row.fusion === 'None' ? 'neutral' : 'info'}
                        />
                      </td>
                      <td className="py-2 pr-3 text-right text-slate-200">${Number(row.test_rmse).toLocaleString()}</td>
                      <td className="py-2 pr-3 text-right text-slate-300">${Number(row.test_mae).toLocaleString()}</td>
                      <td className="py-2 pr-3 text-right text-slate-300">{row.test_r2}</td>
                      <td className="py-2 pr-3 text-right text-emerald-400 font-bold">{row.test_mda}%</td>
                      <td className="py-2 pr-3 text-right text-cyan-400">{row.test_regime_accuracy}%</td>
                      <td className="py-2 pr-3 text-right text-purple-300">{row.test_regime_f1}%</td>
                      <td className="py-2 text-right text-slate-400">
                        {row.training_seconds}s ({String(row.device).toUpperCase()})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </SectionCard>
    </div>
  );
};
