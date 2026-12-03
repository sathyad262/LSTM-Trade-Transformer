import React from 'react';
import { Activity, Layers } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { SectionCard } from '../SectionCard';
import { StatusBadge } from '../StatusBadge';

interface Props {
  monitor: any;
  fallbackHistory?: Array<{ epoch: number; train_loss: number; val_loss: number }>;
  fallbackLabel?: string;
}

export const LiveTrainingMonitorSection: React.FC<Props> = ({
  monitor,
  fallbackHistory = [],
  fallbackLabel,
}) => {
  const history = monitor?.history?.length > 0 ? monitor.history : fallbackHistory;
  const hw = monitor?.hardware;

  const badgeVariant =
    monitor?.status === 'completed'
      ? 'bull'
      : monitor?.status === 'failed'
      ? 'bear'
      : monitor?.active
      ? 'info'
      : 'neutral';

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
          3. Live Training Monitor
        </h2>
        <p className="text-xs text-slate-400">
          Real-time PyTorch epoch streaming, validation early stopping, learning-rate tracking, and CPU/GPU utilization
        </p>
      </div>

      <SectionCard
        title={
          monitor?.active
            ? `Active Job: ${monitor.job_type.toUpperCase()} — ${monitor.model_name || monitor.model_key}`
            : fallbackLabel || 'Training & Validation Loss Curves'
        }
        subtitle={monitor?.message || 'Idle — launch training, benchmark, ablation, or walk-forward below'}
        action={
          <div className="flex items-center gap-2">
            {monitor?.step_index > 0 && monitor?.total_steps > 1 && (
              <StatusBadge text={`Step ${monitor.step_index}/${monitor.total_steps}`} variant="info" />
            )}
            <StatusBadge text={String(monitor?.status || 'IDLE').toUpperCase()} variant={badgeVariant} />
          </div>
        }
      >
        <div className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs mono-num bg-[#080e1d] border border-slate-800 rounded-lg p-3">
            <div>
              <div className="text-slate-500">Epoch</div>
              <div className="text-white font-semibold">
                {monitor?.current_epoch ?? 0} / {monitor?.total_epochs ?? 0}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Train Loss</div>
              <div className="text-cyan-300 font-semibold">{monitor?.train_loss ?? '—'}</div>
            </div>
            <div>
              <div className="text-slate-500">Val Loss</div>
              <div className="text-amber-300 font-semibold">{monitor?.val_loss ?? '—'}</div>
            </div>
            <div>
              <div className="text-slate-500">Best Val Loss</div>
              <div className="text-emerald-400 font-semibold">{monitor?.best_val_loss ?? '—'}</div>
            </div>
            <div>
              <div className="text-slate-500">Device / RAM</div>
              <div className="text-slate-200 font-semibold">
                {String(hw?.device || 'cpu').toUpperCase()} • {hw?.ram_percent ?? 0}%
              </div>
            </div>
          </div>

          <div className="space-y-1">
            <div className="flex justify-between text-[11px] mono-num text-slate-400">
              <span className="flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-cyan-400" />
                Progress
              </span>
              <span>{monitor?.progress_pct ?? 0}%</span>
            </div>
            <div className="w-full h-2.5 bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all duration-300"
                style={{ width: `${monitor?.progress_pct || 0}%` }}
              />
            </div>
          </div>

          {monitor?.error && (
            <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/40 rounded px-3 py-2">
              {monitor.error}
            </div>
          )}

          <div className="h-[260px]">
            {history.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-slate-500 text-xs gap-2">
                <Layers className="w-8 h-8 opacity-40" />
                <span>No epoch logs yet. Launch a PyTorch training experiment to stream live loss curves.</span>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="epoch" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                  <Legend />
                  <Line type="monotone" dataKey="train_loss" name="Training Loss" stroke="#38bdf8" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="val_loss" name="Validation Loss" stroke="#f59e0b" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </SectionCard>
    </div>
  );
};
