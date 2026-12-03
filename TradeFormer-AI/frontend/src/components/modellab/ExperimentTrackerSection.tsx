import React from 'react';
import { LineChart as LineIcon } from 'lucide-react';
import { SectionCard } from '../SectionCard';
import { StatusBadge } from '../StatusBadge';

interface Props {
  experiments: any[];
  selectedExperimentId: number | null;
  onInspectExperiment: (id: number) => void;
}

export const ExperimentTrackerSection: React.FC<Props> = ({
  experiments,
  selectedExperimentId,
  onInspectExperiment,
}) => (
  <div className="space-y-4">
    <div>
      <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
        8. Experiment Tracker
      </h2>
      <p className="text-xs text-slate-400">
        Persistent SQLite experiment ledger surviving restarts — click any run to inspect its epoch loss logs
      </p>
    </div>

    <SectionCard
      title={`Experiment History (${experiments.length} Runs)`}
      subtitle="Every experiment stores hyperparameters, device used, epoch logs, and train/val/test metrics"
    >
      <div className="overflow-x-auto max-h-[340px]">
        <table className="w-full text-xs text-left">
          <thead className="text-slate-400 border-b border-slate-800 uppercase sticky top-0 bg-[#0b1222]">
            <tr>
              <th className="py-2 pr-3">ID</th>
              <th className="py-2 pr-3">Experiment</th>
              <th className="py-2 pr-3">Type</th>
              <th className="py-2 pr-3">Status</th>
              <th className="py-2 pr-3 text-right">Epochs</th>
              <th className="py-2 pr-3 text-right">Val Loss</th>
              <th className="py-2 pr-3 text-right">Test RMSE</th>
              <th className="py-2 pr-3 text-right">Test MDA</th>
              <th className="py-2 pr-3 text-right">Device / Time</th>
              <th className="py-2 text-right">Logs</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 mono-num">
            {experiments.length === 0 ? (
              <tr>
                <td colSpan={10} className="py-6 text-center text-slate-500">
                  No persisted Model Lab experiments yet.
                </td>
              </tr>
            ) : (
              experiments.map((exp) => {
                const test = exp.metrics?.test;
                const active = exp.id === selectedExperimentId;
                return (
                  <tr
                    key={exp.id}
                    className={`hover:bg-slate-800/40 ${active ? 'bg-cyan-950/30' : ''}`}
                  >
                    <td className="py-2 pr-3 text-slate-400">#{exp.id}</td>
                    <td className="py-2 pr-3">
                      <div className="font-semibold text-white font-sans">{exp.experiment_name}</div>
                      <div className="text-[10px] text-slate-500">
                        LB={exp.lookback} ({exp.lookback_mode}) • {String(exp.created_at).slice(0, 19).replace('T', ' ')}
                      </div>
                    </td>
                    <td className="py-2 pr-3 uppercase text-slate-400">{exp.experiment_type}</td>
                    <td className="py-2 pr-3">
                      <StatusBadge
                        text={String(exp.status).toUpperCase()}
                        variant={
                          exp.status === 'completed'
                            ? 'bull'
                            : exp.status === 'failed'
                            ? 'bear'
                            : 'info'
                        }
                      />
                    </td>
                    <td className="py-2 pr-3 text-right text-slate-300">
                      {exp.epochs_trained}/{exp.epochs_configured}
                    </td>
                    <td className="py-2 pr-3 text-right text-amber-300">
                      {exp.best_val_loss != null ? Number(exp.best_val_loss).toFixed(4) : '—'}
                    </td>
                    <td className="py-2 pr-3 text-right text-slate-200">
                      {test ? `$${Number(test.rmse).toLocaleString()}` : '—'}
                    </td>
                    <td className="py-2 pr-3 text-right text-emerald-400 font-semibold">
                      {test ? `${test.mda}%` : '—'}
                    </td>
                    <td className="py-2 pr-3 text-right text-slate-400">
                      {String(exp.device).toUpperCase()} • {exp.training_seconds}s
                    </td>
                    <td className="py-2 text-right">
                      <button
                        onClick={() => onInspectExperiment(exp.id)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] text-cyan-300"
                      >
                        <LineIcon className="w-3 h-3" />
                        Inspect
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </SectionCard>
  </div>
);
