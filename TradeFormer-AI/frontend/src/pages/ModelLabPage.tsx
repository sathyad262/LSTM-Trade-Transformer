import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';
import { ModelLabAPI } from '../services/modelLabService';
import { OverviewSection } from '../components/modellab/OverviewSection';
import { HistoricalDataCenterSection } from '../components/modellab/HistoricalDataCenterSection';
import { AutomatedTrainingCenterSection } from '../components/modellab/AutomatedTrainingCenterSection';
import { ArchitectureLabSection } from '../components/modellab/ArchitectureLabSection';
import { LiveTrainingMonitorSection } from '../components/modellab/LiveTrainingMonitorSection';
import { BenchmarkSection } from '../components/modellab/BenchmarkSection';
import { AblationSection } from '../components/modellab/AblationSection';
import { ExplainabilitySection } from '../components/modellab/ExplainabilitySection';
import { WalkForwardSection } from '../components/modellab/WalkForwardSection';
import { ExperimentTrackerSection } from '../components/modellab/ExperimentTrackerSection';
import { ModelRegistrySection } from '../components/modellab/ModelRegistrySection';
import type { ModelKey, SymbolCode, TimeframeCode } from '../types';

interface Props {
  symbol: SymbolCode;
  timeframe: TimeframeCode;
  modelKey: ModelKey;
  onModelChange: (m: ModelKey) => void;
}

type LabTab =
  | 'all'
  | 'datacenter'
  | 'automated'
  | 'architectures'
  | 'monitor'
  | 'benchmark'
  | 'ablation'
  | 'explainability'
  | 'walkforward'
  | 'experiments'
  | 'registry';

const TABS: Array<{ id: LabTab; label: string }> = [
  { id: 'all', label: 'Full Studio' },
  { id: 'datacenter', label: 'Historical Data' },
  { id: 'automated', label: 'Automated 72-Config' },
  { id: 'architectures', label: 'Architectures' },
  { id: 'monitor', label: 'Live Monitor' },
  { id: 'benchmark', label: 'Benchmarking' },
  { id: 'ablation', label: 'Ablation Study' },
  { id: 'explainability', label: 'Explainable AI' },
  { id: 'walkforward', label: 'Walk-Forward' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'registry', label: 'Model Registry' },
];

export const ModelLabPage: React.FC<Props> = ({
  symbol,
  timeframe,
  modelKey,
  onModelChange,
}) => {
  const [activeTab, setActiveTab] = useState<LabTab>('all');
  const [overview, setOverview] = useState<any>(null);
  const [architectures, setArchitectures] = useState<any[]>([]);
  const [monitor, setMonitor] = useState<any>(null);
  const [leaderboard, setLeaderboard] = useState<any[]>([]);
  const [ablationResults, setAblationResults] = useState<any[]>([]);
  const [walkForwardResults, setWalkForwardResults] = useState<any[]>([]);
  const [explainability, setExplainability] = useState<any>(null);
  const [experiments, setExperiments] = useState<any[]>([]);
  const [versions, setVersions] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [downloadState, setDownloadState] = useState<any>(null);
  const [matrixData, setMatrixData] = useState<any>(null);
  const [atomicCheckpoints, setAtomicCheckpoints] = useState<any[]>([]);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const [inspectedExpId, setInspectedExpId] = useState<number | null>(null);
  const [inspectedLogs, setInspectedLogs] = useState<any[]>([]);
  const [inspectedLabel, setInspectedLabel] = useState<string | undefined>(undefined);

  const [xaiLoading, setXaiLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);

  const loadAllData = useCallback(async () => {
    try {
      const [ov, arch, mon, bench, abl, wf, exps, reg, dsRes, matRes, ckptRes] = await Promise.all([
        ModelLabAPI.overview(symbol, timeframe),
        ModelLabAPI.architectures(),
        ModelLabAPI.monitor(),
        ModelLabAPI.benchmark(symbol, timeframe),
        ModelLabAPI.ablation(symbol, timeframe),
        ModelLabAPI.walkForward(symbol, timeframe),
        ModelLabAPI.experiments(symbol, timeframe, 50),
        ModelLabAPI.registry(symbol, timeframe),
        ModelLabAPI.datasets(),
        ModelLabAPI.automatedMatrix(),
        ModelLabAPI.checkpoints(),
      ]);
      setOverview(ov);
      setArchitectures(arch.models || []);
      setMonitor(mon);
      setLeaderboard(bench.leaderboard || []);
      setAblationResults(abl.results || []);
      setWalkForwardResults(wf.results || []);
      setExperiments(exps.experiments || []);
      setVersions(reg.versions || []);
      setDatasets(dsRes.datasets || []);
      setDownloadState(dsRes.download_state || null);
      setMatrixData(matRes);
      setAtomicCheckpoints(ckptRes.checkpoints || []);

      // Load logs of latest experiment if nothing inspected yet
      const expList = exps.experiments || [];
      if (expList.length > 0 && !mon.active) {
        const latestExp = expList[0];
        const detail = await ModelLabAPI.experimentDetail(latestExp.id);
        setInspectedExpId(latestExp.id);
        setInspectedLogs(detail.logs || []);
        setInspectedLabel(`Persisted Epoch Logs — #${latestExp.id} ${latestExp.experiment_name}`);
      }
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Failed to load Model Lab data');
    }
  }, [symbol, timeframe]);

  const loadExplainability = useCallback(async () => {
    setXaiLoading(true);
    try {
      const res = await ModelLabAPI.explainability(symbol, timeframe, modelKey);
      setExplainability(res);
    } catch {
      // handled gracefully in section
    } finally {
      setXaiLoading(false);
    }
  }, [symbol, timeframe, modelKey]);

  const startPolling = useCallback(() => {
    if (pollRef.current) return;
    pollRef.current = window.setInterval(async () => {
      try {
        const [mon, matRes, dsRes] = await Promise.all([
          ModelLabAPI.monitor(),
          ModelLabAPI.automatedMatrix(),
          ModelLabAPI.datasets(),
        ]);
        setMonitor(mon);
        setMatrixData(matRes);
        setDatasets(dsRes.datasets || []);
        setDownloadState(dsRes.download_state || null);
        const stillBusy = Boolean(mon.active || matRes?.orchestrator?.running || dsRes?.download_state?.active);
        if (!stillBusy) {
          if (pollRef.current) {
            clearInterval(pollRef.current);
            pollRef.current = null;
          }
          await loadAllData();
          await loadExplainability();
        }
      } catch {
        // ignore transient poll hiccup
      }
    }, 2000);
  }, [loadAllData, loadExplainability]);

  useEffect(() => {
    loadAllData();
  }, [loadAllData]);

  useEffect(() => {
    loadExplainability();
  }, [loadExplainability]);

  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  const handleStartTrain = async (payload: Record<string, any>) => {
    setError(null);
    try {
      await ModelLabAPI.train(payload);
      const mon = await ModelLabAPI.monitor();
      setMonitor(mon);
      startPolling();
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Training launch failed');
    }
  };

  const handleRunBenchmark = async (modelKeys: ModelKey[], epochs: number) => {
    setError(null);
    try {
      await ModelLabAPI.runBenchmark({
        symbol,
        timeframe,
        model_keys: modelKeys,
        epochs,
        batch_size: 32,
        use_pacf_lookback: true,
      });
      const mon = await ModelLabAPI.monitor();
      setMonitor(mon);
      startPolling();
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Benchmark launch failed');
    }
  };

  const handleRunAblation = async (epochs: number) => {
    setError(null);
    try {
      await ModelLabAPI.runAblation({ symbol, timeframe, epochs, batch_size: 32 });
      const mon = await ModelLabAPI.monitor();
      setMonitor(mon);
      startPolling();
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Ablation launch failed');
    }
  };

  const handleRunWalkForward = async (nFolds: number, foldEpochs: number) => {
    setError(null);
    try {
      await ModelLabAPI.runWalkForward({
        symbol,
        timeframe,
        model_key: modelKey,
        n_folds: nFolds,
        fold_epochs: foldEpochs,
      });
      const mon = await ModelLabAPI.monitor();
      setMonitor(mon);
      startPolling();
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Walk-forward launch failed');
    }
  };

  const handleInspectExperiment = async (expId: number) => {
    try {
      const detail = await ModelLabAPI.experimentDetail(expId);
      setInspectedExpId(expId);
      setInspectedLogs(detail.logs || []);
      setInspectedLabel(`Persisted Epoch Logs — #${detail.id} ${detail.experiment_name}`);
    } catch {
      // ignore
    }
  };

  const handleUpdateStage = async (
    versionId: number,
    stage: 'Staging' | 'Production' | 'Archived'
  ) => {
    await ModelLabAPI.updateStage(versionId, stage);
    await loadAllData();
  };

  const handleVerifyCheckpoint = (versionId: number) => ModelLabAPI.verifyCheckpoint(versionId);

  const handleDownloadAll = async (resume: boolean) => {
    setError(null);
    try {
      await ModelLabAPI.downloadDatasets({ symbols: ['BTCUSDT', 'ETHUSDT', 'BNBUSDT'], resume });
      startPolling();
      await loadAllData();
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Download launch failed');
    }
  };

  const handleValidateDatasets = async () => {
    setBusyAction('validate');
    try {
      const res = await ModelLabAPI.validateDatasets();
      setDatasets(res.datasets || []);
    } finally {
      setBusyAction(null);
    }
  };

  const handleGenerateFeatures = async () => {
    setBusyAction('features');
    try {
      await ModelLabAPI.generateFeatures(['BTCUSDT', 'ETHUSDT', 'BNBUSDT']);
      await loadAllData();
    } finally {
      setBusyAction(null);
    }
  };

  const handleStartAutomatedBatch = async (payload: any) => {
    setError(null);
    try {
      await ModelLabAPI.automatedStart(payload);
      startPolling();
      await loadAllData();
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Failed to queue automated training');
    }
  };

  const handlePauseAuto = async () => {
    await ModelLabAPI.automatedPause();
    await loadAllData();
  };

  const handleResumeAuto = async () => {
    await ModelLabAPI.automatedResume();
    startPolling();
    await loadAllData();
  };

  const handleCancelAuto = async () => {
    await ModelLabAPI.automatedCancel();
    await loadAllData();
  };

  const handleActivateAtomic = async (checkpointId: string) => {
    await ModelLabAPI.activateCheckpoint(checkpointId);
    await loadAllData();
  };

  const handleVerifyAtomic = (checkpointId: string) => ModelLabAPI.verifyAtomicCheckpoint(checkpointId);

  const show = (tab: LabTab) => activeTab === 'all' || activeTab === tab;
  const jobActive = Boolean(monitor?.active || matrixData?.orchestrator?.running);

  return (
    <div className="space-y-6">
      {/* Header + Sub-Section Navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Model Lab & Training Studio</h1>
          <p className="text-xs text-slate-400">
            End-to-end PyTorch research workbench — benchmarking, ablation studies, SHAP & attention XAI, walk-forward validation, and versioned checkpoint registry
          </p>
        </div>
        <button
          onClick={() => {
            loadAllData();
            loadExplainability();
          }}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-200"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh Lab
        </button>
      </div>

      {/* Section Filter Tabs */}
      <div className="flex flex-wrap gap-1.5 border-b border-slate-800 pb-3">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setActiveTab(t.id)}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors border ${
              activeTab === t.id
                ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                : 'bg-slate-900/70 text-slate-400 border-slate-800 hover:text-slate-200'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {error && (
        <div className="terminal-card border-rose-500/40 bg-rose-500/5 px-4 py-3 flex items-center gap-2 text-xs text-rose-300">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* 1. Model Performance Overview (always shown at top) */}
      <OverviewSection overview={overview} symbol={symbol} timeframe={timeframe} />

      {/* A. Historical Data Center */}
      {show('datacenter') && (
        <HistoricalDataCenterSection
          datasets={datasets}
          downloadState={downloadState}
          onDownloadAll={handleDownloadAll}
          onValidate={handleValidateDatasets}
          onGenerateFeatures={handleGenerateFeatures}
          busyAction={busyAction}
        />
      )}

      {/* B. Automated 72-Config Training Center */}
      {show('automated') && (
        <AutomatedTrainingCenterSection
          matrixData={matrixData}
          selectedSymbol={symbol}
          selectedTimeframe={timeframe}
          selectedModel={modelKey}
          onStartBatch={handleStartAutomatedBatch}
          onPause={handlePauseAuto}
          onResume={handleResumeAuto}
          onCancel={handleCancelAuto}
        />
      )}

      {/* 2. Model Architecture Laboratory */}
      {show('architectures') && (
        <ArchitectureLabSection
          architectures={architectures}
          leaderboard={leaderboard}
          selectedModel={modelKey}
          onSelectModel={onModelChange}
          symbol={symbol}
          timeframe={timeframe}
          jobActive={jobActive}
          onStartTrain={handleStartTrain}
        />
      )}

      {/* 3. Live Training Monitor */}
      {show('monitor') && (
        <LiveTrainingMonitorSection
          monitor={monitor}
          fallbackHistory={inspectedLogs}
          fallbackLabel={inspectedLabel}
        />
      )}

      {/* 4. Model Benchmarking */}
      {show('benchmark') && (
        <BenchmarkSection
          leaderboard={leaderboard}
          symbol={symbol}
          timeframe={timeframe}
          jobActive={jobActive}
          onRunBenchmark={handleRunBenchmark}
        />
      )}

      {/* 5. Ablation Study */}
      {show('ablation') && (
        <AblationSection
          ablationResults={ablationResults}
          symbol={symbol}
          timeframe={timeframe}
          jobActive={jobActive}
          onRunAblation={handleRunAblation}
        />
      )}

      {/* 6. Explainable AI */}
      {show('explainability') && (
        <ExplainabilitySection
          explainability={explainability}
          loading={xaiLoading}
          selectedModel={modelKey}
          onRefresh={loadExplainability}
        />
      )}

      {/* 7. Walk-Forward Validation */}
      {show('walkforward') && (
        <WalkForwardSection
          walkForwardResults={walkForwardResults}
          symbol={symbol}
          timeframe={timeframe}
          selectedModel={modelKey}
          jobActive={jobActive}
          onRunWalkForward={handleRunWalkForward}
        />
      )}

      {/* 8. Experiment Tracker */}
      {show('experiments') && (
        <ExperimentTrackerSection
          experiments={experiments}
          selectedExperimentId={inspectedExpId}
          onInspectExperiment={handleInspectExperiment}
        />
      )}

      {/* 9. Model Registry */}
      {show('registry') && (
        <ModelRegistrySection
          versions={versions}
          atomicCheckpoints={atomicCheckpoints}
          onUpdateStage={handleUpdateStage}
          onVerifyCheckpoint={handleVerifyCheckpoint}
          onActivateAtomic={handleActivateAtomic}
          onVerifyAtomic={handleVerifyAtomic}
        />
      )}
    </div>
  );
};
