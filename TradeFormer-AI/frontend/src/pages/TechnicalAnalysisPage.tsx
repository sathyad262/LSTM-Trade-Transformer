import React, { useEffect, useState } from 'react';
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CandlestickChart } from '../charts/CandlestickChart';
import { MetricCard } from '../components/MetricCard';
import { SectionCard } from '../components/SectionCard';
import { MarketAPI } from '../services/api';
import type { CandleRecord, SymbolCode, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
}

export const TechnicalAnalysisPage: React.FC<Props> = ({ symbol, timeframe }) => {
  const [records, setRecords] = useState<CandleRecord[]>([]);
  const [latest, setLatest] = useState<CandleRecord | null>(null);
  const [overlays, setOverlays] = useState({
    sma20: false,
    sma50: true,
    ema9: true,
    ema21: true,
    ema50: false,
    ema200: true,
    bollinger: true,
    vwap: false,
    volume: true,
  });

  useEffect(() => {
    MarketAPI.indicators(symbol, timeframe, 220)
      .then((res) => {
        setRecords(res.records || []);
        setLatest(res.latest || null);
      })
      .catch(console.error);
  }, [symbol, timeframe]);

  const toggle = (key: keyof typeof overlays) =>
    setOverlays((prev) => ({ ...prev, [key]: !prev[key] }));

  const oscData = records.slice(-120).map((r) => ({
    time: new Date(r.open_time).toISOString().slice(5, 16).replace('T', ' '),
    rsi: r.rsi_14,
    macd: r.macd,
    signal: r.macd_signal,
    hist: r.macd_hist,
    atr: r.atr_14,
    mfi: r.mfi_14,
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-white">Technical Analysis Engine</h1>
        <p className="text-xs text-slate-400">
          Interactive Trend, Momentum, Volatility, and Volume indicators for {symbol} ({timeframe})
        </p>
      </div>

      {latest && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <MetricCard label="RSI (14)" value={latest.rsi_14?.toFixed(1) ?? '—'} accent={(latest.rsi_14 ?? 50) > 70 ? 'bear' : (latest.rsi_14 ?? 50) < 30 ? 'bull' : 'neutral'} />
          <MetricCard label="MACD Hist" value={latest.macd_hist?.toFixed(2) ?? '—'} accent={(latest.macd_hist ?? 0) >= 0 ? 'bull' : 'bear'} />
          <MetricCard label="Stoch %K" value={latest.stoch_k?.toFixed(1) ?? '—'} />
          <MetricCard label="ATR (14)" value={latest.atr_14?.toFixed(2) ?? '—'} sublabel={latest.atr_pct ? `${(latest.atr_pct * 100).toFixed(2)}%` : ''} accent="warn" />
          <MetricCard label="BB Width" value={latest.bb_width ? `${(latest.bb_width * 100).toFixed(2)}%` : '—'} />
          <MetricCard label="MFI (14)" value={latest.mfi_14?.toFixed(1) ?? '—'} accent="cyan" />
        </div>
      )}

      <SectionCard
        title="Candlestick & Overlay Indicators"
        subtitle="Toggle moving averages, Bollinger Bands, VWAP, and Volume directly on the chart"
        action={
          <div className="flex flex-wrap gap-1.5">
            {(Object.keys(overlays) as Array<keyof typeof overlays>).map((k) => (
              <button
                key={k}
                onClick={() => toggle(k)}
                className={`px-2.5 py-1 rounded text-[11px] font-semibold uppercase border transition-colors ${
                  overlays[k]
                    ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50'
                    : 'bg-slate-900 text-slate-400 border-slate-700 hover:text-slate-200'
                }`}
              >
                {k}
              </button>
            ))}
          </div>
        }
      >
        <CandlestickChart candles={records} height={380} overlays={overlays} />
      </SectionCard>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <SectionCard title="RSI (14) & MFI (14) Momentum" subtitle="Overbought (70) / Oversold (30) zones">
          <div className="h-[240px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={oscData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={30} />
                <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                <ReferenceLine y={70} stroke="#f43f5e" strokeDasharray="3 3" />
                <ReferenceLine y={30} stroke="#10b981" strokeDasharray="3 3" />
                <Line type="monotone" dataKey="rsi" name="RSI 14" stroke="#38bdf8" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="mfi" name="MFI 14" stroke="#a78bfa" strokeWidth={1.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard title="MACD (12, 26, 9)" subtitle="MACD Line, Signal Line, and Histogram">
          <div className="h-[240px]">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={oscData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={30} />
                <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
                <ReferenceLine y={0} stroke="#475569" />
                <Bar dataKey="hist" name="Histogram" fill="#38bdf8" fillOpacity={0.35} />
                <Line type="monotone" dataKey="macd" name="MACD" stroke="#10b981" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="signal" name="Signal" stroke="#f59e0b" strokeWidth={1.5} dot={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>

      <SectionCard title="Average True Range (ATR 14)" subtitle="Rolling market volatility in quote currency">
        <div className="h-[200px]">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={oscData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={30} />
              <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0b1222', borderColor: '#334155', fontSize: 12 }} />
              <Line type="monotone" dataKey="atr" name="ATR 14" stroke="#f59e0b" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </SectionCard>
    </div>
  );
};
