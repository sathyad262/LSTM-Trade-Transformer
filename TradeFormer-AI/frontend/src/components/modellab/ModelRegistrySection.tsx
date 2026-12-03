import React, { useState } from 'react';
import { Archive, CheckCircle2, Rocket, ShieldCheck } from 'lucide-react';
import { SectionCard } from '../SectionCard';
import { StatusBadge } from '../StatusBadge';

interface Props {
  versions: any[];
  atomicCheckpoints?: any[];
  onUpdateStage: (versionId: number, stage: 'Staging' | 'Production' | 'Archived') => Promise<void>;
  onVerifyCheckpoint: (versionId: number) => Promise<any>;
  onActivateAtomic?: (checkpointId: string) => Promise<any>;
  onVerifyAtomic?: (checkpointId: string) => Promise<any>;
}

export const ModelRegistrySection: React.FC<Props> = ({
  versions,
  atomicCheckpoints = [],
  onUpdateStage,
  onVerifyCheckpoint,
  onActivateAtomic,
  onVerifyAtomic,
}) => {
  const [verifyMsg, setVerifyMsg] = useState<string | null>(null);
  const [verifyingId, setVerifyingId] = useState<number | string | null>(null);

  const handleVerifyAtomic = async (checkpointId: string) => {
    if (!onVerifyAtomic) return;
    setVerifyingId(checkpointId);
    setVerifyMsg(null);
    try {
      const res = await onVerifyAtomic(checkpointId);
      setVerifyMsg(
        res.verified
          ? `Verified ${checkpointId}: SHA-256 valid, ${res.parameter_count.toLocaleString()} params, latency ${res.inference_latency_ms}ms on ${String(res.device).toUpperCase()}.`
          : `Integrity check failed for ${checkpointId}: ${res.error}`
      );
    } catch (err: any) {
      setVerifyMsg(`Verification error: ${err?.response?.data?.detail || err?.message}`);
    } finally {
      setVerifyingId(null);
    }
  };

  const handleActivateAtomic = async (checkpointId: string) => {
    if (!onActivateAtomic) return;
    setVerifyMsg(null);
    try {
      await onActivateAtomic(checkpointId);
      setVerifyMsg(`Activated ${checkpointId} for live AI Prediction.`);
    } catch (err: any) {
      setVerifyMsg(`Activation failed: ${err?.response?.data?.detail || err?.message}`);
    }
  };

  const handleVerify = async (versionId: number) => {
    setVerifyingId(versionId);
    setVerifyMsg(null);
    try {
      const res = await onVerifyCheckpoint(versionId);
      setVerifyMsg(
        `Verified ${res.version_tag} (${res.model_key}): reloaded ${res.parameter_count.toLocaleString()} params (${(res.checkpoint_bytes / 1024).toFixed(1)} KB), scaler fitted=${res.scaler_fitted}, forward pass OK on ${String(res.device).toUpperCase()}.`
      );
    } catch (err: any) {
      setVerifyMsg(`Verification failed: ${err?.response?.data?.detail || err?.message}`);
    } finally {
      setVerifyingId(null);
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
          9. Model Registry & Checkpoint Versioning
        </h2>
        <p className="text-xs text-slate-400">
          Manage versioned PyTorch checkpoints (`Staging` / `Production` / `Archived`) and verify disk reload integrity
        </p>
      </div>

      <SectionCard
        title={`Verified Prediction Checkpoints (${atomicCheckpoints.length})`}
        subtitle="Atomic SHA-256 verified checkpoints in models/registry/{ASSET}/{TIMEFRAME}/ directly loaded by AI Prediction"
      >
        {verifyMsg && (
          <div className="mb-4 text-xs text-emerald-300 bg-emerald-500/10 border border-emerald-500/40 rounded-lg px-3.5 py-2.5 flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>{verifyMsg}</span>
          </div>
        )}

        <div className="overflow-x-auto max-h-[300px] mb-6">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800 uppercase sticky top-0 bg-[#0b1222]">
              <tr>
                <th className="py-2 pr-3">Checkpoint ID</th>
                <th className="py-2 pr-3">Architecture</th>
                <th className="py-2 pr-3">Asset / TF</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3 text-right">Val / Test MDA</th>
                <th className="py-2 pr-3 text-right">Test RMSE</th>
                <th className="py-2 pr-3 text-right">Latency</th>
                <th className="py-2 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 mono-num">
              {atomicCheckpoints.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-5 text-center text-slate-500">
                    No automated registry checkpoints yet. Train a configuration in the Automated Training Center above.
                  </td>
                </tr>
              ) : (
                atomicCheckpoints.map((c) => (
                  <tr key={c.checkpoint_id} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 font-bold text-cyan-300">
                      {c.checkpoint_id}
                      <div className="text-[10px] text-slate-500 font-normal truncate max-w-[220px]" title={c.checkpoint_dir}>
                        {c.training_date_start} → {c.training_date_end}
                      </div>
                    </td>
                    <td className="py-2 pr-3 font-sans text-white font-medium">{c.architecture}</td>
                    <td className="py-2 pr-3 text-slate-300">
                      {c.symbol} / <span className="text-cyan-300">{c.timeframe}</span>
                    </td>
                    <td className="py-2 pr-3">
                      <StatusBadge
                        text={c.is_active_for_prediction ? 'ACTIVE FOR PREDICTION' : c.status}
                        variant={c.is_active_for_prediction ? 'bull' : 'info'}
                      />
                    </td>
                    <td className="py-2 pr-3 text-right text-emerald-400 font-semibold">
                      {c.val_metrics?.mda ?? '—'}% / {c.test_metrics?.mda ?? '—'}%
                    </td>
                    <td className="py-2 pr-3 text-right text-slate-200">
                      ${Number(c.test_metrics?.rmse ?? 0).toLocaleString()}
                    </td>
                    <td className="py-2 pr-3 text-right text-slate-400">{c.inference_latency_ms} ms</td>
                    <td className="py-2 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        {!c.is_active_for_prediction && onActivateAtomic && (
                          <button
                            onClick={() => handleActivateAtomic(c.checkpoint_id)}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/35 border border-emerald-500/40 text-[11px] text-emerald-300"
                          >
                            <Rocket className="w-3 h-3" />
                            Activate for Prediction
                          </button>
                        )}
                        {onVerifyAtomic && (
                          <button
                            onClick={() => handleVerifyAtomic(c.checkpoint_id)}
                            disabled={verifyingId === c.checkpoint_id}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-500/40 text-[11px] text-cyan-300"
                          >
                            <ShieldCheck className="w-3 h-3" />
                            {verifyingId === c.checkpoint_id ? 'Checking...' : 'Verify SHA'}
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <SectionCard
        title={`Experiment Model Versions (${versions.length})`}
        subtitle="Immutable versioned checkpoints persisted from single-model & benchmark experiments"
      >

        <div className="overflow-x-auto max-h-[340px]">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800 uppercase sticky top-0 bg-[#0b1222]">
              <tr>
                <th className="py-2 pr-3">Version</th>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Stage</th>
                <th className="py-2 pr-3 text-right">Params</th>
                <th className="py-2 pr-3 text-right">Test MDA</th>
                <th className="py-2 pr-3 text-right">Test RMSE</th>
                <th className="py-2 pr-3 text-right">Regime Acc</th>
                <th className="py-2 text-right">Lifecycle & Integrity</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 mono-num">
              {versions.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-6 text-center text-slate-500">
                    No registered model versions yet. Train a model to auto-register version v1.1.0.
                  </td>
                </tr>
              ) : (
                versions.map((v) => (
                  <tr key={v.id} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 font-bold text-cyan-300">
                      {v.version_tag}
                      <div className="text-[10px] text-slate-500 font-normal">Exp #{v.experiment_id}</div>
                    </td>
                    <td className="py-2 pr-3">
                      <div className="font-semibold text-white font-sans">{v.model_name}</div>
                      <div className="text-[10px] text-slate-500">
                        {v.symbol} ({v.timeframe}) • {String(v.device).toUpperCase()}
                      </div>
                    </td>
                    <td className="py-2 pr-3">
                      <StatusBadge
                        text={String(v.stage).toUpperCase()}
                        variant={
                          v.stage === 'Production'
                            ? 'bull'
                            : v.stage === 'Staging'
                            ? 'info'
                            : 'neutral'
                        }
                      />
                    </td>
                    <td className="py-2 pr-3 text-right text-slate-300">
                      {Number(v.parameter_count).toLocaleString()}
                    </td>
                    <td className="py-2 pr-3 text-right text-emerald-400 font-semibold">{v.test_mda}%</td>
                    <td className="py-2 pr-3 text-right text-slate-200">${Number(v.test_rmse).toLocaleString()}</td>
                    <td className="py-2 pr-3 text-right text-cyan-400">{v.test_regime_acc}%</td>
                    <td className="py-2 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        {v.stage !== 'Production' && (
                          <button
                            onClick={() => onUpdateStage(v.id, 'Production')}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/35 border border-emerald-500/40 text-[11px] text-emerald-300"
                            title="Promote to Production"
                          >
                            <Rocket className="w-3 h-3" />
                            Promote
                          </button>
                        )}
                        {v.stage !== 'Archived' && (
                          <button
                            onClick={() => onUpdateStage(v.id, 'Archived')}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] text-slate-300"
                            title="Archive Version"
                          >
                            <Archive className="w-3 h-3" />
                            Archive
                          </button>
                        )}
                        <button
                          onClick={() => handleVerify(v.id)}
                          disabled={verifyingId === v.id}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-500/40 text-[11px] text-cyan-300"
                          title="Reload weights & run PyTorch verification pass"
                        >
                          <ShieldCheck className="w-3 h-3" />
                          {verifyingId === v.id ? 'Checking...' : 'Verify'}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
};
