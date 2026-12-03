import React from 'react';
import { Award, Cpu, FlaskConical, HardDrive, Layers, Target } from 'lucide-react';
import { MetricCard } from '../MetricCard';
import { StatusBadge } from '../StatusBadge';

interface Props {
  overview: any;
  symbol: string;
  timeframe: string;
}

export const OverviewSection: React.FC<Props> = ({ overview, symbol, timeframe }) => {
  const hw = overview?.hardware;
  const isCuda = Boolean(hw?.cuda_available && hw?.device === 'cuda');

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
            1. Model Performance Overview
          </h2>
          <p className="text-xs text-slate-400">
            Live out-of-sample KPIs and real compute hardware telemetry for {symbol} ({timeframe})
          </p>
        </div>
        {hw && (
          <div className="flex flex-wrap items-center gap-2 text-xs mono-num bg-slate-900/90 border border-slate-800 px-3 py-1.5 rounded-lg">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            <StatusBadge
              text={isCuda ? `CUDA GPU: ${hw.gpu_name}` : 'COMPUTE: CPU (FALLBACK)'}
              variant={isCuda ? 'bull' : 'info'}
            />
            <span className="text-slate-600">|</span>
            <HardDrive className="w-3.5 h-3.5 text-slate-400" />
            <span className="text-slate-300">
              RAM {hw.ram_used_gb}/{hw.ram_total_gb} GB ({hw.ram_percent}%)
            </span>
            <span className="text-slate-600">|</span>
            <span className="text-slate-400">CPU {hw.cpu_percent}%</span>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Best Test MDA"
          value={overview?.best_mda ? `${overview.best_mda.value}%` : 'No Runs Yet'}
          sublabel={
            overview?.best_mda
              ? `${overview.best_mda.model_name} (Exp #${overview.best_mda.experiment_id})`
              : 'Run training or benchmark below'
          }
          accent={overview?.best_mda ? 'bull' : 'neutral'}
          icon={<Target className="w-4 h-4" />}
        />
        <MetricCard
          label="Lowest Test RMSE"
          value={
            overview?.best_rmse
              ? `$${Number(overview.best_rmse.value).toLocaleString(undefined, { maximumFractionDigits: 2 })}`
              : 'No Runs Yet'
          }
          sublabel={
            overview?.best_rmse
              ? `${overview.best_rmse.model_name} (Exp #${overview.best_rmse.experiment_id})`
              : 'Out-of-sample blind test'
          }
          accent={overview?.best_rmse ? 'cyan' : 'neutral'}
          icon={<Award className="w-4 h-4" />}
        />
        <MetricCard
          label="Persisted Experiments"
          value={`${overview?.completed_experiments ?? 0} / ${overview?.total_experiments ?? 0}`}
          sublabel={`Ablations: ${overview?.ablation_runs ?? 0} • Walk-Forward: ${overview?.walk_forward_runs ?? 0}`}
          icon={<FlaskConical className="w-4 h-4" />}
        />
        <MetricCard
          label="Model Registry"
          value={`${overview?.registered_versions ?? 0} Versions`}
          sublabel={`${overview?.registered_architectures ?? 6} Architectures • ${overview?.production_versions ?? 0} Production`}
          accent="cyan"
          icon={<Layers className="w-4 h-4" />}
        />
      </div>
    </div>
  );
};
