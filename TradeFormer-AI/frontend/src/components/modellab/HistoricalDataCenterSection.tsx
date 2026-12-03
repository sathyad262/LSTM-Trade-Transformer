import React from 'react';
import { CheckCircle2, Database, Download, Loader2, RefreshCw, Sparkles } from 'lucide-react';
import { SectionCard } from '../SectionCard';
import { StatusBadge } from '../StatusBadge';

interface Props {
  datasets: any[];
  downloadState: any;
  onDownloadAll: (resume: boolean) => Promise<void>;
  onValidate: () => Promise<void>;
  onGenerateFeatures: () => Promise<void>;
  busyAction: string | null;
}

export const HistoricalDataCenterSection: React.FC<Props> = ({
  datasets,
  downloadState,
  onDownloadAll,
  onValidate,
  onGenerateFeatures,
  busyAction,
}) => {
  const isDownloading = Boolean(downloadState?.active);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold uppercase tracking-wider text-cyan-300">
            A. Historical Data Center (Binance Public Data 2017+)
          </h2>
          <p className="text-xs text-slate-400">
            Canonical 1-minute Parquet archives from data.binance.vision resampled chronologically into 15m, 1h, 4h, and 1d
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => onDownloadAll(false)}
            disabled={isDownloading || busyAction !== null}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-xs font-semibold text-white"
          >
            {isDownloading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
            Download All Historical Data
          </button>
          <button
            onClick={() => onDownloadAll(true)}
            disabled={isDownloading || busyAction !== null}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-slate-700 text-xs font-medium text-cyan-200"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Update Missing Data
          </button>
          <button
            onClick={onValidate}
            disabled={isDownloading || busyAction !== null}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-slate-700 text-xs font-medium text-slate-200"
          >
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
            {busyAction === 'validate' ? 'Validating...' : 'Validate Datasets'}
          </button>
          <button
            onClick={onGenerateFeatures}
            disabled={isDownloading || busyAction !== null}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600/80 hover:bg-indigo-500 disabled:opacity-50 text-xs font-semibold text-white"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {busyAction === 'features' ? 'Generating...' : 'Generate Features'}
          </button>
        </div>
      </div>

      {/* Live Download Progress Bar */}
      {(isDownloading || downloadState?.status === 'FAILED') && (
        <div className="terminal-card border-cyan-500/40 p-4 space-y-2 text-xs">
          <div className="flex items-center justify-between mono-num">
            <span className="text-cyan-300 font-semibold flex items-center gap-2">
              {isDownloading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              {downloadState.message}
            </span>
            <span className="text-slate-300">{downloadState.progress_pct}%</span>
          </div>
          <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all"
              style={{ width: `${downloadState.progress_pct || 0}%` }}
            />
          </div>
          {downloadState.error && <div className="text-rose-400">{downloadState.error}</div>}
        </div>
      )}

      {/* Three Asset Dataset Cards (BTCUSDT, ETHUSDT, BNBUSDT) */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {datasets.map((ds) => {
          const valid = ds.validation_status === 'VALID';
          return (
            <SectionCard
              key={ds.symbol}
              title={ds.symbol}
              subtitle={
                ds.earliest_date && ds.latest_date
                  ? `${ds.earliest_date} → ${ds.latest_date}`
                  : 'No historical archives synced yet'
              }
              action={
                <StatusBadge
                  text={ds.validation_status}
                  variant={valid ? 'bull' : ds.validation_status === 'MISSING' ? 'warn' : 'bear'}
                />
              }
            >
              <div className="space-y-3 text-xs mono-num">
                <div className="grid grid-cols-2 gap-2 bg-[#080e1d] border border-slate-800 rounded-lg p-2.5">
                  <div>
                    <div className="text-[10px] text-slate-500 uppercase">Canonical 1m Candles</div>
                    <div className="text-sm font-bold text-white">
                      {Number(ds.total_1m_candles || 0).toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-500 uppercase">Disk Size</div>
                    <div className="text-sm font-bold text-cyan-300">{ds.total_size_mb} MB</div>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <div className="text-[10px] text-slate-500 uppercase flex items-center gap-1">
                    <Database className="w-3 h-3" /> Resampled Timeframes
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(['15m', '1h', '4h', '1d'] as const).map((tf) => {
                      const t = ds.timeframes?.[tf];
                      return (
                        <div
                          key={tf}
                          className="flex items-center justify-between px-2 py-1 rounded bg-slate-900/90 border border-slate-800 text-[11px]"
                        >
                          <span className="text-slate-300 font-semibold">{tf}</span>
                          <span className={t?.available ? 'text-emerald-400' : 'text-slate-500'}>
                            {t?.available ? `${Number(t.total_candles).toLocaleString()}` : '—'}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            </SectionCard>
          );
        })}
      </div>
    </div>
  );
};
