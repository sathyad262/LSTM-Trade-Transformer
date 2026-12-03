import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { SectionCard } from '../components/SectionCard';
import { StatusBadge } from '../components/StatusBadge';
import { AnalyticsAPI, MarketAPI } from '../services/api';
import type { CandleRecord, SymbolCode, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
}

export const DataExplorerPage: React.FC<Props> = ({ symbol, timeframe }) => {
  const [featData, setFeatData] = useState<any>(null);
  const [records, setRecords] = useState<CandleRecord[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    Promise.all([
      AnalyticsAPI.featureImportance(symbol, timeframe),
      MarketAPI.indicators(symbol, timeframe, 80),
    ])
      .then(([fi, ind]) => {
        setFeatData(fi);
        setRecords((ind.records || []).slice(-30).reverse());
      })
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [symbol, timeframe]);

  const shapRankings = (featData?.shap?.rankings || []).slice(0, 16);
  const corr = featData?.correlation;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Data Explorer & SHAP Feature Importance</h1>
          <p className="text-xs text-slate-400">
            Inspect historical OHLCV records, indicator statistics, XGBoost+SHAP rankings, PACF lags, and correlations
          </p>
        </div>
        <a
          href={MarketAPI.exportCsvUrl(symbol, timeframe, 1000)}
          download={`${symbol}_${timeframe}_tradeformer.csv`}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-white"
        >
          <Download className="w-3.5 h-3.5" />
          Export CSV
        </a>
      </div>

      {loading ? (
        <div className="text-slate-400 text-sm">Computing XGBoost + SHAP feature importance & dataset statistics...</div>
      ) : (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* SHAP Feature Importance */}
            <SectionCard
              title="XGBoost + SHAP Feature Importance (Train-Only)"
              subtitle={`Method: ${featData?.shap?.method} | PACF optimal lookback: ${featData?.pacf?.lookback} candles`}
              action={
                <StatusBadge
                  text={`${featData?.shap?.selected_features?.length || 0} Selected`}
                  variant="info"
                />
              }
            >
              <div className="h-[360px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={shapRankings} layout="vertical" margin={{ left: 30 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                    <YAxis dataKey="feature" type="category" stroke="#cbd5e1" tick={{ fontSize: 10 }} width={115} />
                    <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                    <Bar dataKey="shap_importance" name="Mean |SHAP|" radius={[0, 4, 4, 0]}>
                      {shapRankings.map((r: any) => (
                        <Cell key={r.feature} fill={r.selected ? '#38bdf8' : '#475569'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </SectionCard>

            {/* Dataset Statistics */}
            <SectionCard
              title="Dataset Summary Statistics"
              subtitle={`Cleaned rows: ${featData?.total_rows} | Duplicates removed: ${featData?.clean_report?.duplicates_removed ?? 0}`}
            >
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800 uppercase">
                    <tr>
                      <th className="py-2 pr-3">Feature</th>
                      <th className="py-2 pr-3 text-right">Mean</th>
                      <th className="py-2 pr-3 text-right">Std</th>
                      <th className="py-2 pr-3 text-right">Min</th>
                      <th className="py-2 pr-3 text-right">Median</th>
                      <th className="py-2 text-right">Max</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 mono-num">
                    {(featData?.dataset_stats || []).map((st: any) => (
                      <tr key={st.feature} className="hover:bg-slate-800/30">
                        <td className="py-2 pr-3 font-semibold text-slate-200">{st.feature}</td>
                        <td className="py-2 pr-3 text-right text-slate-300">{st.mean.toFixed(4)}</td>
                        <td className="py-2 pr-3 text-right text-slate-300">{st.std.toFixed(4)}</td>
                        <td className="py-2 pr-3 text-right text-slate-400">{st.min.toFixed(4)}</td>
                        <td className="py-2 pr-3 text-right text-slate-300">{st.median.toFixed(4)}</td>
                        <td className="py-2 text-right text-slate-300">{st.max.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </SectionCard>
          </div>

          {/* Correlation Matrix Heatmap */}
          {corr && corr.features?.length > 0 && (
            <SectionCard title="Feature Correlation Matrix (Top SHAP Features)">
              <div className="overflow-x-auto">
                <table className="text-[10px] mono-num border-collapse">
                  <thead>
                    <tr>
                      <th className="p-1.5 text-left text-slate-400">Feature</th>
                      {corr.features.map((f: string) => (
                        <th key={f} className="p-1.5 text-slate-400 font-medium">
                          {f.slice(0, 9)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {corr.features.map((rowFeat: string, i: number) => (
                      <tr key={rowFeat}>
                        <td className="p-1.5 text-slate-300 font-medium whitespace-nowrap">{rowFeat}</td>
                        {corr.values[i].map((val: number, j: number) => {
                          const alpha = Math.min(0.85, Math.abs(val) * 0.75);
                          const bg =
                            val >= 0
                              ? `rgba(16, 185, 129, ${alpha})`
                              : `rgba(244, 63, 94, ${alpha})`;
                          return (
                            <td
                              key={j}
                              style={{ backgroundColor: bg }}
                              className="p-1.5 text-center text-white border border-slate-900/60"
                            >
                              {val.toFixed(2)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </SectionCard>
          )}

          {/* OHLCV + Indicators Preview */}
          <SectionCard title="Historical OHLCV & Indicators Table (Latest 30 Rows)">
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800 uppercase">
                  <tr>
                    <th className="py-2 pr-3">UTC Time</th>
                    <th className="py-2 pr-3 text-right">Open</th>
                    <th className="py-2 pr-3 text-right">High</th>
                    <th className="py-2 pr-3 text-right">Low</th>
                    <th className="py-2 pr-3 text-right">Close</th>
                    <th className="py-2 pr-3 text-right">Volume</th>
                    <th className="py-2 pr-3 text-right">EMA 21</th>
                    <th className="py-2 pr-3 text-right">RSI 14</th>
                    <th className="py-2 text-right">ATR 14</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 mono-num">
                  {records.map((r) => (
                    <tr key={r.open_time} className="hover:bg-slate-800/30">
                      <td className="py-1.5 pr-3 text-slate-400">
                        {new Date(r.open_time).toISOString().slice(0, 16).replace('T', ' ')}
                      </td>
                      <td className="py-1.5 pr-3 text-right text-slate-300">{r.open.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right text-slate-300">{r.high.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right text-slate-300">{r.low.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right text-white font-semibold">{r.close.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right text-slate-300">{r.volume.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right text-cyan-300">{r.ema_21?.toFixed(2) ?? '—'}</td>
                      <td className="py-1.5 pr-3 text-right text-slate-300">{r.rsi_14?.toFixed(1) ?? '—'}</td>
                      <td className="py-1.5 text-right text-amber-300">{r.atr_14?.toFixed(2) ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SectionCard>
        </>
      )}
    </div>
  );
};
