import React, { useState } from 'react';
import { Cpu, Loader2, Pause, Play, RotateCcw, Square } from 'lucide-react';
import { SectionCard } from '../SectionCard';
import { StatusBadge } from '../StatusBadge';
import type { ModelKey, TimeframeCode } from '../../types';

interface Props {
  matrixData: any;
  selectedSymbol: string;
  selectedTimeframe: TimeframeCode;
  selectedModel: ModelKey;
  onStartBatch: (payload: {
    symbols: string[];
    model_keys: ModelKey[];
    timeframes: TimeframeCode[];
    epochs: number;
    batch_size: number;
    skip_already_ready: boolean;
  }) => Promise<void>;
  onPause: () => Promise<void>;
  onResume: () => Promise<void>;
  onCancel: () => Promise<void>;
}

const ALL_MODELS: ModelKey[] = [
  'lstm',
  'gru',
  'transformer',
  'hybrid_lstm',
  'hybrid_gru',
  'hybrid_three_stream',
];
const ALL_ASSETS = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT'];
const ALL_TFS: TimeframeCode[] = ['15m', '1h', '4h', '1d'];

const statusVariant = (s: string) => {
  if (s === 'READY FOR PREDICTION' || s === 'CHECKPOINT SAVED') return 'bull';
  if (s === 'FAILED') return 'bear';
  if (s === 'NOT TRAINED') return 'neutral';
  return 'info';
};

export const AutomatedTrainingCenterSection: React.FC<Props> = ({
  matrixData,
  selectedSymbol,
  selectedTimeframe,
  selectedModel,
  onStartBatch,
  onPause,
  onResume,
  onCancel,
}) => {
  const [epochs, setEpochs] = useState(20);
  const [batchSize, setBatchSize] = useState(32);
  const [skipReady, setSkipReady] = useState(true);
  const [assetFilter, setAssetFilter] = useState<string>('ALL');

  const orch = matrixData?.orchestrator;
  const counts = matrixData?.counts || { ready: 0, pending: 0, failed: 0, not_trained: 72 };
  const rows = (matrixData?.matrix || []).filter(
    (r: any) => assetFilter === 'ALL' || r.symbol === assetFilter
  );
  const isRunning = Boolean(orch?.running);
  const isPaused = Boolean(orch?.paused);
  const activeAsset = ALL_ASSETS.includes(selectedSymbol) ? selectedSymbol : 'BTCUSDT';

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
            B. Automated 72-Configuration Training Center
          </h2>
          <p className="text-xs text-slate-400">
            Sequential AdamW + Huber training across 6 Models × 3 Assets × 4 Timeframes with pause, resume, cancel & restart recovery
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs mono-num">
          <StatusBadge text={`READY: ${counts.ready}/72`} variant="bull" />
          <StatusBadge text={`PENDING: ${counts.pending}`} variant="info" />
          <StatusBadge text={`NOT TRAINED: ${counts.not_trained}`} variant="neutral" />
          {counts.failed > 0 && <StatusBadge text={`FAILED: ${counts.failed}`} variant="bear" />}
        </div>
      </div>

      <SectionCard
        title="Orchestrator Controls & Real-Time Job State"
        subtitle={orch?.message || 'Queue configurations sequentially to protect 8 GB RAM / RTX 2050 VRAM'}
        action={
          <StatusBadge
            text={String(orch?.status || 'IDLE')}
            variant={statusVariant(String(orch?.status || 'IDLE'))}
          />
        }
      >
        <div className="space-y-4">
          {/* Batch Trigger Buttons */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5 text-slate-400 bg-slate-900 border border-slate-800 rounded px-2.5 py-1.5">
              Epochs:
              <input
                type="number"
                min={3}
                max={100}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-12 bg-transparent text-white mono-num focus:outline-none"
              />
            </label>
            <label className="flex items-center gap-1.5 text-slate-400 bg-slate-900 border border-slate-800 rounded px-2.5 py-1.5">
              Batch:
              <select
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="bg-slate-900 text-white mono-num focus:outline-none"
              >
                <option value={16}>16</option>
                <option value={32}>32</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-slate-300 px-2 cursor-pointer">
              <input
                type="checkbox"
                checked={skipReady}
                onChange={(e) => setSkipReady(e.target.checked)}
              />
              Skip Already Ready
            </label>

            <button
              onClick={() =>
                onStartBatch({
                  symbols: ALL_ASSETS,
                  model_keys: ALL_MODELS,
                  timeframes: ALL_TFS,
                  epochs,
                  batch_size: batchSize,
                  skip_already_ready: skipReady,
                })
              }
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 font-semibold text-white"
            >
              <Play className="w-3.5 h-3.5" />
              Train All Models (72)
            </button>

            <button
              onClick={() =>
                onStartBatch({
                  symbols: [activeAsset],
                  model_keys: [selectedModel],
                  timeframes: [selectedTimeframe],
                  epochs,
                  batch_size: batchSize,
                  skip_already_ready: false,
                })
              }
              className="px-3 py-1.5 rounded-lg bg-emerald-600/80 hover:bg-emerald-500 font-semibold text-white"
            >
              Train Selected ({activeAsset} • {selectedModel} • {selectedTimeframe})
            </button>

            <button
              onClick={() =>
                onStartBatch({
                  symbols: [activeAsset],
                  model_keys: ALL_MODELS,
                  timeframes: ALL_TFS,
                  epochs,
                  batch_size: batchSize,
                  skip_already_ready: skipReady,
                })
              }
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 font-medium"
            >
              Train Selected Asset ({activeAsset})
            </button>

            <button
              onClick={() =>
                onStartBatch({
                  symbols: ALL_ASSETS,
                  model_keys: ALL_MODELS,
                  timeframes: [selectedTimeframe],
                  epochs,
                  batch_size: batchSize,
                  skip_already_ready: skipReady,
                })
              }
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 font-medium"
            >
              Train Selected TF ({selectedTimeframe})
            </button>

            {/* Pause / Resume / Cancel */}
            <div className="flex items-center gap-1.5 ml-auto">
              {isRunning && !isPaused && (
                <button
                  onClick={onPause}
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 text-amber-300 font-semibold"
                >
                  <Pause className="w-3.5 h-3.5" /> Pause
                </button>
              )}
              {(isPaused || counts.pending > 0) && (
                <button
                  onClick={onResume}
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-300 font-semibold"
                >
                  <RotateCcw className="w-3.5 h-3.5" /> Resume
                </button>
              )}
              {(isRunning || counts.pending > 0) && (
                <button
                  onClick={onCancel}
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-300 font-semibold"
                >
                  <Square className="w-3.5 h-3.5" /> Cancel
                </button>
              )}
            </div>
          </div>

          {/* Real-Time Telemetry Readout */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs mono-num bg-[#080e1d] border border-slate-800 rounded-lg p-3">
            <div>
              <div className="text-[10px] text-slate-500 uppercase">Current Config</div>
              <div className="text-white font-semibold truncate">
                {orch?.current_symbol
                  ? `${orch.current_symbol} ${orch.current_model_key} (${orch.current_timeframe})`
                  : '—'}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-slate-500 uppercase">Experiment #</div>
              <div className="text-cyan-300 font-semibold">
                {orch?.experiment_number ?? 0} / {orch?.total_experiments ?? 0}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-slate-500 uppercase">Epoch</div>
              <div className="text-white font-semibold flex items-center gap-1">
                {isRunning && <Loader2 className="w-3 h-3 animate-spin text-cyan-400" />}
                {orch?.epoch ?? 0} / {orch?.total_epochs ?? 0}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-slate-500 uppercase">Train / Val Loss</div>
              <div className="text-amber-300 font-semibold">
                {orch?.train_loss ?? '—'} / {orch?.val_loss ?? '—'}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-slate-500 uppercase">Best Val / Dur</div>
              <div className="text-emerald-400 font-semibold">
                {orch?.best_val_loss ?? '—'} ({orch?.duration_seconds ?? 0}s)
              </div>
            </div>
            <div>
              <div className="text-[10px] text-slate-500 uppercase flex items-center gap-1">
                <Cpu className="w-3 h-3" /> Hardware
              </div>
              <div className="text-slate-200 font-semibold">
                {String(orch?.hardware?.device || 'cpu').toUpperCase()} • RAM {orch?.hardware?.ram_percent ?? 0}%
              </div>
            </div>
          </div>

          {/* 72-Configuration Coverage Matrix */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-300">
                72-Configuration Training Status Matrix
              </span>
              <div className="flex gap-1">
                {['ALL', ...ALL_ASSETS].map((a) => (
                  <button
                    key={a}
                    onClick={() => setAssetFilter(a)}
                    className={`px-2 py-0.5 rounded text-[11px] font-semibold border ${
                      assetFilter === a
                        ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40'
                        : 'bg-slate-900 text-slate-400 border-slate-800'
                    }`}
                  >
                    {a}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto max-h-[300px]">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800 uppercase sticky top-0 bg-[#0b1222]">
                  <tr>
                    <th className="py-2 pr-3">Asset</th>
                    <th className="py-2 pr-3">TF</th>
                    <th className="py-2 pr-3">Architecture</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Checkpoint ID</th>
                    <th className="py-2 pr-3 text-right">Test MDA</th>
                    <th className="py-2 text-right">Test RMSE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 mono-num">
                  {rows.map((r: any) => (
                    <tr key={`${r.symbol}-${r.timeframe}-${r.model_key}`} className="hover:bg-slate-800/30">
                      <td className="py-1.5 pr-3 font-semibold text-white">{r.symbol}</td>
                      <td className="py-1.5 pr-3 text-cyan-300">{r.timeframe}</td>
                      <td className="py-1.5 pr-3 font-sans text-slate-200">{r.model_name}</td>
                      <td className="py-1.5 pr-3">
                        <StatusBadge text={r.status} variant={statusVariant(r.status)} />
                      </td>
                      <td className="py-1.5 pr-3 text-slate-400">{r.checkpoint_id || '—'}</td>
                      <td className="py-1.5 pr-3 text-right text-emerald-400 font-semibold">
                        {r.test_mda != null ? `${r.test_mda}%` : '—'}
                      </td>
                      <td className="py-1.5 text-right text-slate-200">
                        {r.test_rmse != null ? `$${Number(r.test_rmse).toLocaleString()}` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </SectionCard>
    </div>
  );
};
