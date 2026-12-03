import React, { useState } from 'react';
import {
  Activity,
  BarChart3,
  Brain,
  CandlestickChart as CandleIcon,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  Gauge,
  History,
  Radar,
  Settings,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import type { ModelKey, PageId, SymbolCode, TimeframeCode } from '../types';

interface DashboardLayoutProps {
  activePage: PageId;
  onSelectPage: (p: PageId) => void;
  symbol: SymbolCode;
  onSymbolChange: (s: SymbolCode) => void;
  timeframe: TimeframeCode;
  onTimeframeChange: (tf: TimeframeCode) => void;
  modelKey: ModelKey;
  onModelChange: (m: ModelKey) => void;
  wsConnected: boolean;
  binanceLive: boolean;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ id: PageId; label: string; icon: React.ComponentType<any> }> = [
  { id: 'overview', label: 'Market Overview', icon: Activity },
  { id: 'prediction', label: 'AI Prediction', icon: Brain },
  { id: 'regime', label: 'Market Regime', icon: Radar },
  { id: 'technical', label: 'Technical Analysis', icon: CandleIcon },
  { id: 'risk', label: 'Volatility & Risk', icon: ShieldAlert },
  { id: 'signals', label: 'Trading Signals', icon: TrendingUp },
  { id: 'modellab', label: 'Model Lab', icon: Cpu },
  { id: 'backtesting', label: 'Backtesting', icon: History },
  { id: 'explorer', label: 'Data Explorer', icon: Database },
  { id: 'settings', label: 'Settings', icon: Settings },
];

const MODEL_OPTIONS: Array<{ value: ModelKey; label: string }> = [
  { value: 'hybrid_lstm', label: 'Hybrid Trans-LSTM (Model D)' },
  { value: 'hybrid_gru', label: 'Hybrid Trans-GRU (Model E)' },
  { value: 'hybrid_three_stream', label: 'Three-Stream Hybrid (Model F)' },
  { value: 'lstm', label: 'Standalone LSTM (Model A)' },
  { value: 'gru', label: 'Standalone GRU (Model B)' },
  { value: 'transformer', label: 'Standalone Transformer (Model C)' },
];

export const DashboardLayout: React.FC<DashboardLayoutProps> = ({
  activePage,
  onSelectPage,
  symbol,
  onSymbolChange,
  timeframe,
  onTimeframeChange,
  modelKey,
  onModelChange,
  wsConnected,
  binanceLive,
  children,
}) => {
  const [collapsed, setCollapsed] = useState(false);

  return (
    <div className="min-h-screen flex bg-[#060a14] text-slate-100">
      {/* Collapsible Sidebar */}
      <aside
        className={`sticky top-0 h-screen flex flex-col border-r border-slate-800/80 bg-[#080d1a] transition-all duration-200 z-20 ${
          collapsed ? 'w-[72px]' : 'w-64'
        }`}
      >
        <div className="h-16 px-4 flex items-center justify-between border-b border-slate-800/80">
          {!collapsed && (
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-900/30">
                <BarChart3 className="w-4 h-4 text-white" />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-bold tracking-wide text-white leading-tight truncate">
                  LSTM Trade Transformer
                </div>
                <div className="text-[10px] uppercase tracking-widest text-cyan-400">Quant Terminal</div>
              </div>
            </div>
          )}
          <button
            onClick={() => setCollapsed((c) => !c)}
            className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800/80 transition-colors"
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
          </button>
        </div>

        <nav className="flex-1 py-3 px-2 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activePage === id;
            return (
              <button
                key={id}
                onClick={() => onSelectPage(id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                  active
                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent'
                }`}
                title={collapsed ? label : undefined}
              >
                <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-cyan-400' : 'text-slate-400'}`} />
                {!collapsed && <span className="truncate">{label}</span>}
              </button>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="shrink-0 p-3 border-t border-slate-800/80 text-[11px] text-slate-400 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5">
                <Gauge className="w-3.5 h-3.5 text-amber-400" />
                Execution Mode
              </span>
              <span className="text-amber-300 font-semibold">PAPER ONLY</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Market Feed</span>
              <span className={binanceLive ? 'text-emerald-400 font-semibold' : 'text-amber-400'}>
                {binanceLive ? 'Binance Live' : wsConnected ? 'Syncing' : 'REST / Sample'}
              </span>
            </div>
          </div>
        )}
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Control Bar */}
        <header className="sticky top-0 z-10 h-16 px-6 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#080d1a]/90 backdrop-blur-md">
          <div className="flex items-center gap-3">
            <select
              value={symbol}
              onChange={(e) => onSymbolChange(e.target.value as SymbolCode)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-sm font-semibold text-white mono-num focus:outline-none focus:border-cyan-500"
            >
              <option value="BTCUSDT">BTC / USDT</option>
              <option value="ETHUSDT">ETH / USDT</option>
              <option value="SOLUSDT">SOL / USDT</option>
            </select>

            <div className="flex items-center bg-slate-900 border border-slate-700 rounded-lg p-0.5">
              {(['15m', '1h', '4h', '1d'] as TimeframeCode[]).map((tf) => (
                <button
                  key={tf}
                  onClick={() => onTimeframeChange(tf)}
                  className={`px-2.5 py-1 text-xs font-semibold rounded-md mono-num transition-colors ${
                    timeframe === tf
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {tf}
                </button>
              ))}
            </div>

            <select
              value={modelKey}
              onChange={(e) => onModelChange(e.target.value as ModelKey)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-xs font-medium text-slate-200 focus:outline-none focus:border-cyan-500"
            >
              {MODEL_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-slate-900/90 border border-slate-800 text-xs">
              <span
                className={`w-2 h-2 rounded-full ${
                  binanceLive ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                }`}
              />
              <span className="text-slate-300">
                {binanceLive ? 'Binance WS Live' : 'Historical / REST Mode'}
              </span>
            </div>
          </div>
        </header>

        <main className="flex-1 p-6 overflow-x-hidden">{children}</main>
      </div>
    </div>
  );
};
