import React, { useState } from 'react';
import { FlaskConical, Loader2, Play } from 'lucide-react';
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

interface Props {
  ablationResults: any[];
  symbol: string;
  timeframe: string;
  jobActive: boolean;
  onRunAblation: (epochs: number) => Promise<void>;
}

export const AblationSection: React.FC<Props> = ({
  ablationResults,
  symbol,
  timeframe,
  jobActive,
  onRunAblation,
}) => {
  const [epochs, setEpochs] = useState(12);

  // Show the most recent ablation study group
  const latestStudyId = ablationResults[0]?.study_id;
  const studyRows = latestStudyId
    ? ablationResults.filter((r) => r.study_id === latestStudyId).reverse()
    : [];

  const baselineRow = studyRows.find((r) => r.variant_key === 'full_hybrid_dva_pacf');

  const chartData = studyRows.map((r) => ({
    variant: r.variant_key
      .replace('full_hybrid_dva_pacf', 'Full Hybrid')
      .replace('no_dva_directional_loss', 'No DVA Loss')
      .replace('no_cross_attention', 'No Cross-Attn')
      .replace('fixed_lookback_60', 'Fixed LB=60'),
    'Test MDA %': r.test_mda,
    'Regime Acc %': r.test_regime_acc,
  }));

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
          5. Ablation Study
        </h2>
        <p className="text-xs text-slate-400">
          Independent PyTorch ablation runs quantifying real contributions of DVA Loss, Cross-Attention, and PACF
        </p>
      </div>

      <SectionCard
        title={`Component Ablation Experiments — ${symbol} (${timeframe})`}
        subtitle={
          latestStudyId
            ? `Latest Study ID: ${latestStudyId} (${studyRows.length} real PyTorch variants)`
            : 'Sequentially trains 4 independent variants: Full Hybrid, No DVA, No Cross-Attention, Fixed Lookback=60'
        }
        action={
          <div className="flex items-center gap-2">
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
              onClick={() => onRunAblation(epochs)}
              disabled={jobActive}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-xs font-semibold text-white"
            >
              {jobActive ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              Run Ablation Study
            </button>
          </div>
        }
      >
        {studyRows.length === 0 ? (
          <div className="py-8 flex flex-col items-center gap-2 text-xs text-slate-500">
            <FlaskConical className="w-7 h-7 opacity-40" />
            <span>No ablation studies executed yet for {symbol} ({timeframe}). Click Run Ablation Study above.</span>
          </div>
        ) : (
          <div className="space-y-6">
            <div className="h-[250px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="variant" stroke="#94a3b8" tick={{ fontSize: 11 }} />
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
                    <th className="py-2 pr-3">Variant</th>
                    <th className="py-2 pr-3 text-right">Lookback</th>
                    <th className="py-2 pr-3 text-right">Test RMSE</th>
                    <th className="py-2 pr-3 text-right">Test MAE</th>
                    <th className="py-2 pr-3 text-right">Test MDA</th>
                    <th className="py-2 pr-3 text-right">Δ MDA vs Full</th>
                    <th className="py-2 pr-3 text-right">Regime Acc</th>
                    <th className="py-2 text-right">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 mono-num">
                  {studyRows.map((r) => {
                    const deltaMda = baselineRow ? Number((r.test_mda - baselineRow.test_mda).toFixed(2)) : 0;
                    return (
                      <tr key={r.id} className="hover:bg-slate-800/30">
                        <td className="py-2 pr-3">
                          <div className="font-semibold text-white">{r.variant_label}</div>
                          <div className="text-[11px] text-slate-500 font-sans">{r.description}</div>
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-300">{r.lookback}</td>
                        <td className="py-2 pr-3 text-right text-slate-200">${Number(r.test_rmse).toLocaleString()}</td>
                        <td className="py-2 pr-3 text-right text-slate-300">${Number(r.test_mae).toLocaleString()}</td>
                        <td className="py-2 pr-3 text-right text-emerald-400 font-semibold">{r.test_mda}%</td>
                        <td
                          className={`py-2 pr-3 text-right font-semibold ${
                            r.variant_key === 'full_hybrid_dva_pacf'
                              ? 'text-slate-400'
                              : deltaMda >= 0
                              ? 'text-emerald-400'
                              : 'text-rose-400'
                          }`}
                        >
                          {r.variant_key === 'full_hybrid_dva_pacf'
                            ? 'Baseline'
                            : `${deltaMda >= 0 ? '+' : ''}${deltaMda}%`}
                        </td>
                        <td className="py-2 pr-3 text-right text-cyan-400">{r.test_regime_acc}%</td>
                        <td className="py-2 text-right text-slate-400">{r.training_seconds}s</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </SectionCard>
    </div>
  );
};
