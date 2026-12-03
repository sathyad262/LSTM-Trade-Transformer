import React, { useEffect, useState } from 'react';
import { RefreshCw, TrendingDown, TrendingUp } from 'lucide-react';
import { CandlestickChart } from '../charts/CandlestickChart';
import { SectionCard } from '../components/SectionCard';
import { StatusBadge } from '../components/StatusBadge';
import { MarketAPI } from '../services/api';
import type { LiveTickerUpdate } from '../hooks/useMarketWebSocket';
import type { CandleRecord, SymbolCode, TickerItem, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  onSymbolChange: (s: SymbolCode) => void;
  livePrices: Record<string, LiveTickerUpdate>;
}

const fmtPrice = (v: number) =>
  v >= 1000
    ? `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    : `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 })}`;

const fmtCompact = (v: number) => {
  if (v >= 1e9) return `$${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `$${(v / 1e6).toFixed(2)}M`;
  if (v >= 1e3) return `$${(v / 1e3).toFixed(1)}K`;
  return `$${v.toFixed(0)}`;
};

export const MarketOverviewPage: React.FC<Props> = ({
  symbol,
  timeframe,
  onSymbolChange,
  livePrices,
}) => {
  const [tickers, setTickers] = useState<TickerItem[]>([]);
  const [dataSource, setDataSource] = useState<string>('loading');
  const [candles, setCandles] = useState<CandleRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);

  const loadData = async (refresh = false) => {
    try {
      if (refresh) setSyncing(true);
      else setLoading(true);
      const [ov, ind] = await Promise.all([
        MarketAPI.overview(),
        MarketAPI.indicators(symbol, timeframe, 220),
      ]);
      setTickers(ov.tickers || []);
      setDataSource(ind.data_source || ov.data_source || 'binance');
      setCandles(ind.records || []);
    } catch (err) {
      console.error('Overview load error:', err);
    } finally {
      setLoading(false);
      setSyncing(false);
    }
  };

  useEffect(() => {
    loadData(false);
  }, [symbol, timeframe]);

  const mergedTickers = tickers.map((t) => {
    const live = livePrices[t.symbol];
    if (!live) return t;
    return {
      ...t,
      price: live.price,
      change_24h_pct: live.change_24h_pct,
      high_24h: live.high_24h,
      low_24h: live.low_24h,
      volume_24h: live.volume_24h,
      quote_volume_24h: live.quote_volume_24h,
      live_ws: true,
    };
  });

  const recentCandles = [...candles].slice(-12).reverse();

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Market Overview</h1>
          <p className="text-xs text-slate-400">
            Real-time multi-asset spot monitoring across BTCUSDT, ETHUSDT, and SOLUSDT
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge
            text={
              dataSource === 'historical_sample_mode'
                ? 'SAMPLE HISTORICAL MODE (OFFLINE)'
                : `SOURCE: ${dataSource.toUpperCase()}`
            }
            variant={dataSource === 'historical_sample_mode' ? 'warn' : 'info'}
          />
          <button
            onClick={() => loadData(true)}
            disabled={syncing}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 border border-slate-700 transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${syncing ? 'animate-spin' : ''}`} />
            Sync Binance
          </button>
        </div>
      </div>

      {/* Top 3 Asset Ticker Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {mergedTickers.map((t) => {
          const isUp = t.change_24h_pct >= 0;
          const isSelected = t.symbol === symbol;
          return (
            <button
              key={t.symbol}
              onClick={() => onSymbolChange(t.symbol)}
              className={`terminal-card p-5 text-left transition-all ${
                isSelected
                  ? 'border-cyan-500/60 ring-1 ring-cyan-500/30'
                  : 'hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <span className="text-base font-bold text-white">{t.symbol}</span>
                  {t.live_ws && (
                    <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                  )}
                </div>
                <span
                  className={`inline-flex items-center gap-1 text-xs font-semibold mono-num px-2 py-0.5 rounded ${
                    isUp
                      ? 'bg-emerald-500/15 text-emerald-400'
                      : 'bg-rose-500/15 text-rose-400'
                  }`}
                >
                  {isUp ? <TrendingUp className="w-3 h-3" /> : <TrendingDown className="w-3 h-3" />}
                  {isUp ? '+' : ''}
                  {t.change_24h_pct.toFixed(2)}%
                </span>
              </div>
              <div className="text-2xl font-bold mono-num text-white mb-3">
                {fmtPrice(t.price)}
              </div>
              <div className="grid grid-cols-3 gap-2 text-[11px] text-slate-400 border-t border-slate-800/80 pt-2.5">
                <div>
                  <div className="text-slate-500">24h High</div>
                  <div className="mono-num text-slate-200">{fmtPrice(t.high_24h)}</div>
                </div>
                <div>
                  <div className="text-slate-500">24h Low</div>
                  <div className="mono-num text-slate-200">{fmtPrice(t.low_24h)}</div>
                </div>
                <div>
                  <div className="text-slate-500">24h Quote Vol</div>
                  <div className="mono-num text-slate-200">{fmtCompact(t.quote_volume_24h)}</div>
                </div>
              </div>
            </button>
          );
        })}
      </div>

      {/* Live Candlestick Chart */}
      <SectionCard
        title={`${symbol} — ${timeframe} Live Candlestick Chart`}
        subtitle="TradingView Lightweight Charts with EMA 9 (cyan), EMA 21 (purple), VWAP (teal), and volume"
      >
        {loading ? (
          <div className="h-[380px] flex items-center justify-center text-slate-400 text-sm">
            Loading market candles...
          </div>
        ) : (
          <CandlestickChart
            candles={candles}
            height={380}
            overlays={{ ema9: true, ema21: true, vwap: true, volume: true }}
          />
        )}
      </SectionCard>

      {/* Market Activity Table */}
      <SectionCard
        title="Recent Completed Candle Activity"
        subtitle={`Latest 12 closed ${timeframe} candles stored in SQLite for ${symbol}`}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800 uppercase">
              <tr>
                <th className="py-2 pr-4">Timestamp (UTC)</th>
                <th className="py-2 pr-4 text-right">Open</th>
                <th className="py-2 pr-4 text-right">High</th>
                <th className="py-2 pr-4 text-right">Low</th>
                <th className="py-2 pr-4 text-right">Close</th>
                <th className="py-2 pr-4 text-right">Return</th>
                <th className="py-2 pr-4 text-right">Volume</th>
                <th className="py-2 text-right">RSI 14</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 mono-num">
              {recentCandles.map((c) => {
                const ret = (c.log_return ?? 0) * 100;
                return (
                  <tr key={c.open_time} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-4 text-slate-300">
                      {new Date(c.open_time).toISOString().replace('T', ' ').slice(0, 16)}
                    </td>
                    <td className="py-2 pr-4 text-right text-slate-300">{fmtPrice(c.open)}</td>
                    <td className="py-2 pr-4 text-right text-slate-300">{fmtPrice(c.high)}</td>
                    <td className="py-2 pr-4 text-right text-slate-300">{fmtPrice(c.low)}</td>
                    <td className="py-2 pr-4 text-right font-semibold text-white">{fmtPrice(c.close)}</td>
                    <td
                      className={`py-2 pr-4 text-right font-medium ${
                        ret >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {ret >= 0 ? '+' : ''}
                      {ret.toFixed(3)}%
                    </td>
                    <td className="py-2 pr-4 text-right text-slate-300">{c.volume.toFixed(2)}</td>
                    <td className="py-2 text-right text-slate-300">
                      {c.rsi_14 != null ? c.rsi_14.toFixed(1) : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
};
