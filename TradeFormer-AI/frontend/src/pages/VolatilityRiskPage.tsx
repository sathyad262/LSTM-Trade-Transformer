import React, { useEffect, useState } from 'react';
import { ShieldAlert } from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { MetricCard } from '../components/MetricCard';
import { SectionCard } from '../components/SectionCard';
import { StatusBadge } from '../components/StatusBadge';
import { AnalyticsAPI } from '../services/api';
import type { ModelKey, SymbolCode, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  modelKey: ModelKey;
}

export const VolatilityRiskPage: React.FC<Props> = ({ symbol, timeframe, modelKey }) => {
  const [risk, setRisk] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    AnalyticsAPI.risk(symbol, timeframe, modelKey)
      .then(setRisk)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [symbol, timeframe, modelKey]);

  if (loading || !risk) {
    return <div className="text-slate-400 text-sm">Computing volatility & risk analytics...</div>;
  }

  const score = Number(risk.risk_score || 0);
  const scoreColor =
    score < 35 ? 'text-emerald-400' : score < 60 ? 'text-amber-400' : 'text-rose-400';
  const barColor =
    score < 35 ? 'bg-emerald-500' : score < 60 ? 'bg-amber-500' : 'bg-rose-500';

  const volData = (risk.volatility_series || []).map((v: any) => ({
    time: new Date(v.open_time).toISOString().slice(5, 16).replace('T', ' '),
    'ATR %': v.atr_pct,
    'Rolling Vol %': v.rolling_vol_pct,
    'BB Width %': v.bb_width_pct,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Volatility Forecasting & Risk Estimation</h1>
          <p className="text-xs text-slate-400">
            ATR, realized volatility, downside deviation, max drawdown, and volatility-adjusted position sizing
          </p>
        </div>
        <StatusBadge
          text={`RISK LEVEL: ${String(risk.risk_level).toUpperCase()} (${score.toFixed(1)}/100)`}
          variant={score < 35 ? 'bull' : score < 60 ? 'warn' : 'bear'}
        />
      </div>

      {/* Risk Score Meter */}
      <SectionCard
        title="Composite Quantitative Risk Score (0 – 100)"
        subtitle={
          risk.model_trained
            ? `Blends ${modelKey} risk prediction head with empirical ATR%, realized volatility, and downside risk`
            : 'Empirical market risk estimate (train a model in Model Lab to blend neural risk head)'
        }
      >
        <div className="flex flex-col md:flex-row items-center gap-6">
          <div className="flex items-center gap-3 shrink-0">
            <ShieldAlert className={`w-10 h-10 ${scoreColor}`} />
            <div>
              <div className={`text-4xl font-bold mono-num ${scoreColor}`}>{score.toFixed(1)}</div>
              <div className="text-xs text-slate-400 uppercase tracking-wider">{risk.risk_level} Risk</div>
            </div>
          </div>
          <div className="flex-1 w-full space-y-2">
            <div className="w-full h-4 bg-slate-800 rounded-full overflow-hidden">
              <div className={`h-full ${barColor} transition-all`} style={{ width: `${Math.min(100, score)}%` }} />
            </div>
            <div className="flex justify-between text-[11px] text-slate-500 mono-num">
              <span>0 (Calm)</span>
              <span>35 (Moderate)</span>
              <span>60 (Elevated)</span>
              <span>80+ (Extreme)</span>
            </div>
          </div>
        </div>
      </SectionCard>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Predicted Volatility"
          value={`${risk.predicted_volatility_pct.toFixed(3)}%`}
          sublabel={`Class: ${risk.volatility_class}`}
          accent="cyan"
        />
        <MetricCard
          label="Current Realized Vol"
          value={`${risk.current_volatility_pct.toFixed(3)}%`}
          sublabel={`Downside Dev: ${risk.downside_deviation_pct.toFixed(3)}%`}
        />
        <MetricCard
          label="ATR (14)"
          value={`$${risk.atr_14.toLocaleString()}`}
          sublabel={`${risk.atr_pct.toFixed(3)}% of price`}
          accent="warn"
        />
        <MetricCard
          label="Historical Max Drawdown"
          value={`${risk.historical_max_drawdown_pct.toFixed(2)}%`}
          sublabel="200-candle rolling peak-to-trough"
          accent="bear"
        />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <MetricCard
          label="Recommended Position Size"
          value={`${risk.recommended_position_size_pct.toFixed(2)}%`}
          sublabel="Volatility & risk-score adjusted equity allocation"
          accent="bull"
        />
        <MetricCard
          label="Max Configured Exposure"
          value={`${risk.max_position_exposure_pct.toFixed(1)}%`}
          sublabel={`Risk per trade: ${risk.risk_per_trade_pct}%`}
        />
        <MetricCard
          label="Estimated Stop Distance"
          value={`${risk.stop_distance_pct.toFixed(2)}%`}
          sublabel={`Regime context: ${risk.regime}`}
          accent="warn"
        />
      </div>

      <SectionCard
        title="Volatility Regime Dynamics (ATR % & Realized Volatility)"
        subtitle="Used as the dynamic crypto volatility proxy in the Directional Volatility-Adjusted (DVA) Loss"
      >
        <div className="h-[300px]">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={volData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={30} />
              <YAxis stroke="#64748b" tick={{ fontSize: 11 }} unit="%" />
              <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
              <Legend />
              <Area type="monotone" dataKey="ATR %" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.2} />
              <Area type="monotone" dataKey="Rolling Vol %" stroke="#38bdf8" fill="#38bdf8" fillOpacity={0.2} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </SectionCard>
    </div>
  );
};
