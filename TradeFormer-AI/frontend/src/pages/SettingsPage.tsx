import React, { useEffect, useState } from 'react';
import { Save, Server } from 'lucide-react';
import { SectionCard } from '../components/SectionCard';
import { StatusBadge } from '../components/StatusBadge';
import { SystemAPI } from '../services/api';
import type { AppSettings } from '../types';

export const SettingsPage: React.FC = () => {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [sysStatus, setSysStatus] = useState<any>(null);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([SystemAPI.getSettings(), SystemAPI.status()])
      .then(([s, st]) => {
        setSettings(s);
        setSysStatus(st);
      })
      .catch(console.error);
  }, []);

  const handleSave = async () => {
    if (!settings) return;
    setSavedMsg(null);
    const updated = await SystemAPI.updateSettings(settings);
    setSettings(updated);
    setSavedMsg('Settings saved to SQLite successfully.');
    setTimeout(() => setSavedMsg(null), 3000);
  };

  if (!settings) {
    return <div className="text-slate-400 text-sm">Loading system configuration...</div>;
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Settings & System Diagnostics</h1>
          <p className="text-xs text-slate-400">
            Configure default trading pairs, signal thresholds, risk limits, and inspect live backend health
          </p>
        </div>
        <button
          onClick={handleSave}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white"
        >
          <Save className="w-3.5 h-3.5" />
          Save Settings
        </button>
      </div>

      {savedMsg && (
        <div className="text-xs text-emerald-300 bg-emerald-500/10 border border-emerald-500/40 rounded-lg px-4 py-2.5">
          {savedMsg}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <SectionCard title="Trading & Risk Parameters">
          <div className="grid grid-cols-2 gap-4 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400">Buy Return Threshold</span>
              <input
                type="number"
                step="0.0005"
                value={settings.buy_return_threshold}
                onChange={(e) => setSettings({ ...settings, buy_return_threshold: Number(e.target.value) })}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Sell Return Threshold</span>
              <input
                type="number"
                step="0.0005"
                value={settings.sell_return_threshold}
                onChange={(e) => setSettings({ ...settings, sell_return_threshold: Number(e.target.value) })}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Min Regime Probability</span>
              <input
                type="number"
                step="0.05"
                value={settings.min_regime_probability}
                onChange={(e) => setSettings({ ...settings, min_regime_probability: Number(e.target.value) })}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Max Allowed Risk Score</span>
              <input
                type="number"
                value={settings.max_risk_score}
                onChange={(e) => setSettings({ ...settings, max_risk_score: Number(e.target.value) })}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Risk Per Trade (%)</span>
              <input
                type="number"
                step="0.25"
                value={settings.risk_per_trade_pct}
                onChange={(e) => setSettings({ ...settings, risk_per_trade_pct: Number(e.target.value) })}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Max Position Exposure (%)</span>
              <input
                type="number"
                value={settings.max_position_exposure_pct}
                onChange={(e) => setSettings({ ...settings, max_position_exposure_pct: Number(e.target.value) })}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Stop-Loss ATR Multiplier</span>
              <input
                type="number"
                step="0.25"
                value={settings.stop_loss_atr_mult}
                onChange={(e) => setSettings({ ...settings, stop_loss_atr_mult: Number(e.target.value) })}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Take-Profit ATR Multiplier</span>
              <input
                type="number"
                step="0.25"
                value={settings.take_profit_atr_mult}
                onChange={(e) => setSettings({ ...settings, take_profit_atr_mult: Number(e.target.value) })}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-2 mono-num text-white"
              />
            </label>
          </div>
        </SectionCard>

        <SectionCard
          title="API & Hardware Connection Status"
          action={<Server className="w-4 h-4 text-cyan-400" />}
        >
          {sysStatus && (
            <div className="space-y-3 text-xs">
              <div className="flex justify-between py-2 border-b border-slate-800">
                <span className="text-slate-400">Binance REST API</span>
                <StatusBadge
                  text={sysStatus.binance_rest?.connected ? 'CONNECTED' : 'SAMPLE FALLBACK'}
                  variant={sysStatus.binance_rest?.connected ? 'bull' : 'warn'}
                />
              </div>
              <div className="flex justify-between py-2 border-b border-slate-800">
                <span className="text-slate-400">Binance WebSocket Stream</span>
                <StatusBadge
                  text={sysStatus.binance_ws_connected ? 'LIVE STREAMING' : 'OFFLINE / RETRYING'}
                  variant={sysStatus.binance_ws_connected ? 'bull' : 'warn'}
                />
              </div>
              <div className="flex justify-between py-2 border-b border-slate-800">
                <span className="text-slate-400">Compute Device</span>
                <span className="mono-num text-cyan-300 font-semibold">
                  {String(sysStatus.hardware?.device).toUpperCase()}
                  {sysStatus.hardware?.gpu_name ? ` (${sysStatus.hardware.gpu_name})` : ''}
                </span>
              </div>
              <div className="flex justify-between py-2 border-b border-slate-800">
                <span className="text-slate-400">System Memory</span>
                <span className="mono-num text-slate-200">
                  {sysStatus.hardware?.ram_used_gb} / {sysStatus.hardware?.ram_total_gb} GB (
                  {sysStatus.hardware?.ram_percent}%)
                </span>
              </div>
              <div className="flex justify-between py-2 border-b border-slate-800">
                <span className="text-slate-400">Trained Model Runs</span>
                <span className="mono-num text-emerald-400 font-semibold">{sysStatus.trained_model_runs}</span>
              </div>
              <div className="flex justify-between py-2">
                <span className="text-slate-400">Execution Safety Mode</span>
                <StatusBadge text="PAPER TRADING ONLY" variant="info" />
              </div>
            </div>
          )}
        </SectionCard>
      </div>
    </div>
  );
};
