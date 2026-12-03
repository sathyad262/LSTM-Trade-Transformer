import React, { useState } from 'react';
import { Loader2, Play } from 'lucide-react';
import { SectionCard } from '../SectionCard';
import { StatusBadge } from '../StatusBadge';
import type { ModelKey } from '../../types';

interface Props {
  architectures: any[];
  leaderboard: any[];
  selectedModel: ModelKey;
  onSelectModel: (m: ModelKey) => void;
  symbol: string;
  timeframe: string;
  jobActive: boolean;
  onStartTrain: (payload: Record<string, any>) => Promise<void>;
}

export const ArchitectureLabSection: React.FC<Props> = ({
  architectures,
  leaderboard,
  selectedModel,
  onSelectModel,
  symbol,
  timeframe,
  jobActive,
  onStartTrain,
}) => {
  const [form, setForm] = useState({
    experiment_name: '',
    d_model: 32,
    num_heads: 4,
    hidden_size: 16,
    dropout: 0.2,
    learning_rate: 0.001,
    weight_decay: 0.0001,
    batch_size: 32,
    epochs: 20,
    patience: 8,
    lookback: 60,
    use_pacf_lookback: true,
    scaler_mode: 'hybrid',
  });

  const bestByKey = new Map<string, any>();
  for (const r of leaderboard) bestByKey.set(r.model_key, r);
  const activeArch = architectures.find((a) => a.model_key === selectedModel);

  const handleSubmit = () => {
    onStartTrain({
      symbol,
      timeframe,
      model_key: selectedModel,
      ...form,
      experiment_name: form.experiment_name.trim() || undefined,
    });
  };

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
          2. Model Architecture Laboratory
        </h2>
        <p className="text-xs text-slate-400">
          Six genuine PyTorch architectures (Models A–F) with computed parameter counts & memory-aware training controls
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {architectures.map((m) => {
          const selected = m.model_key === selectedModel;
          const bench = bestByKey.get(m.model_key);
          return (
            <button
              key={m.model_key}
              onClick={() => onSelectModel(m.model_key)}
              className={`terminal-card p-4 text-left transition-all ${
                selected ? 'border-cyan-500/70 ring-1 ring-cyan-500/30' : 'hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-[11px] uppercase tracking-wider text-cyan-400 font-semibold">
                  {m.code} • {m.category}
                </span>
                <StatusBadge
                  text={bench ? `MDA ${bench.test_mda}%` : m.optional ? 'OPTIONAL' : 'READY'}
                  variant={bench ? 'bull' : m.optional ? 'warn' : 'neutral'}
                />
              </div>
              <div className="text-sm font-bold text-white mb-1">{m.name}</div>
              <p className="text-xs text-slate-400 mb-3 line-clamp-2">{m.description}</p>
              <div className="flex flex-wrap gap-1 mb-2.5">
                {(m.streams || []).map((st: string) => (
                  <span
                    key={st}
                    className="text-[10px] px-2 py-0.5 rounded bg-slate-800/90 border border-slate-700 text-slate-300"
                  >
                    {st}
                  </span>
                ))}
              </div>
              <div className="flex items-center justify-between text-[11px] border-t border-slate-800 pt-2 mono-num">
                <span className="text-slate-400">
                  Fusion: <strong className="text-slate-200">{m.fusion}</strong>
                </span>
                <span className="text-cyan-300 font-medium">
                  {Number(m.parameter_count).toLocaleString()} params
                </span>
              </div>
            </button>
          );
        })}
      </div>

      <SectionCard
        title={`Configure & Launch PyTorch Training — ${activeArch?.name || selectedModel}`}
        subtitle={`Target: ${symbol} (${timeframe}) • Jobs execute sequentially to keep 8 GB RAM / RTX 2050 VRAM safe`}
      >
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
          <label className="space-y-1 col-span-2">
            <span className="text-slate-400">Experiment Name (optional)</span>
            <input
              type="text"
              placeholder={`${activeArch?.name || selectedModel} Run`}
              value={form.experiment_name}
              onChange={(e) => setForm({ ...form, experiment_name: e.target.value })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">d_model</span>
            <input
              type="number"
              value={form.d_model}
              onChange={(e) => setForm({ ...form, d_model: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Attention Heads</span>
            <input
              type="number"
              value={form.num_heads}
              onChange={(e) => setForm({ ...form, num_heads: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">RNN Hidden</span>
            <input
              type="number"
              value={form.hidden_size}
              onChange={(e) => setForm({ ...form, hidden_size: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Dropout</span>
            <input
              type="number"
              step="0.05"
              value={form.dropout}
              onChange={(e) => setForm({ ...form, dropout: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Learning Rate</span>
            <input
              type="number"
              step="0.0005"
              value={form.learning_rate}
              onChange={(e) => setForm({ ...form, learning_rate: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Batch Size</span>
            <input
              type="number"
              value={form.batch_size}
              onChange={(e) => setForm({ ...form, batch_size: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Max Epochs</span>
            <input
              type="number"
              value={form.epochs}
              onChange={(e) => setForm({ ...form, epochs: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 mono-num text-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">Lookback</span>
            <input
              type="number"
              value={form.lookback}
              onChange={(e) => setForm({ ...form, lookback: Number(e.target.value) })}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 mono-num text-white"
            />
          </label>
          <label className="flex items-center gap-2 pt-5 text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={form.use_pacf_lookback}
              onChange={(e) => setForm({ ...form, use_pacf_lookback: e.target.checked })}
            />
            PACF Adaptive
          </label>
          <div className="pt-3 flex items-end">
            <button
              onClick={handleSubmit}
              disabled={jobActive}
              className="w-full flex items-center justify-center gap-2 py-2 px-3 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 font-semibold text-white transition-colors"
            >
              {jobActive ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              {jobActive ? 'Busy...' : 'Train Model'}
            </button>
          </div>
        </div>
      </SectionCard>
    </div>
  );
};
