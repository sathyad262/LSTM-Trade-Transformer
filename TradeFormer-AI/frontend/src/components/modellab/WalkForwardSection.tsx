import React, { useState } from 'react';
import { Loader2, Play, Split } from 'lucide-react';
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
import type { ModelKey } from '../../types';

interface Props {
  walkForwardResults: any[];
  symbol: string;
  timeframe: string;
  selectedModel: ModelKey;
  jobActive: boolean;
  onRunWalkForward: (nFolds: number, foldEpochs: number) => Promise<void>;
}

export const WalkForwardSection: React.FC<Props> = ({
  walkForwardResults,
  symbol,
  timeframe,
  selectedModel,
  jobActive,
  onRunWalkForward,
}) => {
  const [nFolds, setNFolds] = useState(3);
  const [foldEpochs, setFoldEpochs] = useState(12);

  const latest = walkForwardResults[0];
  const foldChart = (latest?.folds || []).map((f: any) => ({
    fold: `Fold ${f.fold}`,
    'Test MDA %': f.test_metrics?.mda ?? 0,
    'Regime Acc %': f.test_metrics?.regime_accuracy ?? 0,
  }));

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
          7. Chronological Walk-Forward Validation
        </h2>
        <p className="text-xs text-slate-400">
          Expanding-window out-of-sample evaluation refitting scalers & SHAP feature selection strictly per fold
        </p>
      </div>

      <SectionCard
        title={`Expanding Walk-Forward — ${selectedModel} on ${symbol} (${timeframe})`}
        subtitle={
          latest
            ? `Latest Run: ${latest.model_name} (${latest.n_folds} folds) • Mean MDA ${latest.mean_mda}% • Mean RMSE $${Number(latest.mean_rmse).toLocaleString()}`
            : 'Zero look-ahead leakage: each fold trains only on strictly prior candles'
        }
        action={
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5 text-slate-400">
              Folds:
              <input
                type="number"
                min={2}
                max={6}
                value={nFolds}
                onChange={(e) => setNFolds(Number(e.target.value))}
                className="w-14 bg-slate-900 border border-slate-700 rounded px-2 py-1 mono-num text-white"
              />
            </label>
            <label className="flex items-center gap-1.5 text-slate-400">
              Epochs/Fold:
              <input
                type="number"
                min={3}
                max={40}
                value={foldEpochs}
                onChange={(e) => setFoldEpochs(Number(e.target.value))}
                className="w-14 bg-slate-900 border border-slate-700 rounded px-2 py-1 mono-num text-white"
              />
            </label>
            <button
              onClick={() => onRunWalkForward(nFolds, foldEpochs)}
              disabled={jobActive}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 font-semibold text-white"
            >
              {jobActive ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              Run Walk-Forward
            </button>
          </div>
        }
      >
        {!latest ? (
          <div className="py-8 flex flex-col items-center gap-2 text-xs text-slate-500">
            <Split className="w-7 h-7 opacity-40" />
            <span>No walk-forward validations stored yet for {symbol} ({timeframe}).</span>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="h-[240px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={foldChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="fold" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} unit="%" />
                  <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                  <Legend />
                  <Bar dataKey="Test MDA %" fill="#10b981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Regime Acc %" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800 uppercase">
                  <tr>
                    <th className="py-2 pr-3">Fold</th>
                    <th className="py-2 pr-3 text-right">Train / Test</th>
                    <th className="py-2 pr-3 text-right">RMSE ($)</th>
                    <th className="py-2 pr-3 text-right">MAE ($)</th>
                    <th className="py-2 pr-3 text-right">MDA (%)</th>
                    <th className="py-2 text-right">Regime (%)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 mono-num">
                  {(latest.folds || []).map((f: any) => (
                    <tr key={f.fold} className="hover:bg-slate-800/30">
                      <td className="py-2 pr-3 font-semibold text-white">Fold {f.fold}</td>
                      <td className="py-2 pr-3 text-right text-slate-400">
                        {f.train_rows} / {f.test_rows}
                      </td>
                      <td className="py-2 pr-3 text-right text-slate-200">
                        ${Number(f.test_metrics?.rmse ?? 0).toLocaleString()}
                      </td>
                      <td className="py-2 pr-3 text-right text-slate-300">
                        ${Number(f.test_metrics?.mae ?? 0).toLocaleString()}
                      </td>
                      <td className="py-2 pr-3 text-right text-emerald-400 font-semibold">
                        {f.test_metrics?.mda ?? 0}%
                      </td>
                      <td className="py-2 text-right text-cyan-400">
                        {f.test_metrics?.regime_accuracy ?? 0}%
                      </td>
                    </tr>
                  ))}
                  <tr className="bg-slate-900/80 font-bold">
                    <td className="py-2 pr-3 text-cyan-300">Aggregate</td>
                    <td className="py-2 pr-3 text-right text-slate-400">{latest.n_folds} Folds</td>
                    <td className="py-2 pr-3 text-right text-white">${Number(latest.mean_rmse).toLocaleString()}</td>
                    <td className="py-2 pr-3 text-right text-white">${Number(latest.mean_mae).toLocaleString()}</td>
                    <td className="py-2 pr-3 text-right text-emerald-400">{latest.mean_mda}%</td>
                    <td className="py-2 text-right text-cyan-300">{latest.mean_regime_accuracy}%</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )}
      </SectionCard>
    </div>
  );
};
