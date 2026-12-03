import React from 'react';
import { Eye, RefreshCw } from 'lucide-react';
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
import { SectionCard } from '../SectionCard';
import { StatusBadge } from '../StatusBadge';

interface Props {
  explainability: any;
  loading: boolean;
  selectedModel: string;
  onRefresh: () => void;
}

export const ExplainabilitySection: React.FC<Props> = ({
  explainability,
  loading,
  selectedModel,
  onRefresh,
}) => {
  const shapRows = (explainability?.shap?.rankings || []).slice(0, 14);
  const attn = explainability?.attention;

  const mergedAttn = (attn?.self_attention_lags || []).map((pt: any, idx: number) => ({
    lag: pt.lag,
    'Self-Attention': Number((pt.weight * 100).toFixed(2)),
    'Cross T→R': attn?.cross_t2r_lags?.[idx] ? Number((attn.cross_t2r_lags[idx].weight * 100).toFixed(2)) : undefined,
    'Cross R→T': attn?.cross_r2t_lags?.[idx] ? Number((attn.cross_r2t_lags[idx].weight * 100).toFixed(2)) : undefined,
  }));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
            6. Explainable AI (SHAP & Transformer Attention)
          </h2>
          <p className="text-xs text-slate-400">
            Actual XGBoost + SHAP TreeExplainer feature attribution & extracted PyTorch Multi-Head Attention weights
          </p>
        </div>
        <button
          onClick={onRefresh}
          disabled={loading}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-200"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          Recompute XAI
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <SectionCard
          title="SHAP Feature Importance (Train-Only TreeExplainer)"
          subtitle={`Method: ${explainability?.shap?.method || 'loading...'} • Cyan = selected features`}
          action={
            <StatusBadge
              text={`${explainability?.shap?.selected_features?.length ?? 0} Features`}
              variant="info"
            />
          }
        >
          <div className="h-[310px]">
            {shapRows.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                Loading SHAP feature attributions...
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shapRows} layout="vertical" margin={{ left: 25 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                  <YAxis dataKey="feature" type="category" stroke="#cbd5e1" tick={{ fontSize: 10 }} width={110} />
                  <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                  <Bar dataKey="shap_importance" name="Mean |SHAP|" radius={[0, 4, 4, 0]}>
                    {shapRows.map((r: any) => (
                      <Cell key={r.feature} fill={r.selected ? '#38bdf8' : '#475569'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        <SectionCard
          title={`Transformer Self & Cross-Attention Weights (${selectedModel})`}
          subtitle={attn?.message || 'Loading PyTorch attention weights...'}
          action={
            attn?.available ? (
              <StatusBadge text={`Entropy: ${attn.normalized_entropy}`} variant="bull" />
            ) : (
              <StatusBadge text="NO ATTENTION WEIGHTS" variant="warn" />
            )
          }
        >
          <div className="h-[310px]">
            {!attn?.available || mergedAttn.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center text-xs text-slate-400 gap-2 px-6">
                <Eye className="w-7 h-7 opacity-40" />
                <span>{attn?.message || 'Train a Transformer or Hybrid model to extract genuine attention weights.'}</span>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={mergedAttn}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="lag" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={15} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 10 }} unit="%" />
                  <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                  <Legend />
                  <Area
                    type="monotone"
                    dataKey="Self-Attention"
                    stroke="#38bdf8"
                    fill="#38bdf8"
                    fillOpacity={0.22}
                    strokeWidth={2}
                  />
                  {attn.cross_t2r_lags?.length > 0 && (
                    <Area
                      type="monotone"
                      dataKey="Cross T→R"
                      stroke="#10b981"
                      fill="#10b981"
                      fillOpacity={0.14}
                      strokeWidth={1.8}
                    />
                  )}
                  {attn.cross_r2t_lags?.length > 0 && (
                    <Area
                      type="monotone"
                      dataKey="Cross R→T"
                      stroke="#a855f7"
                      fill="#a855f7"
                      fillOpacity={0.14}
                      strokeWidth={1.8}
                    />
                  )}
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>
      </div>
    </div>
  );
};
