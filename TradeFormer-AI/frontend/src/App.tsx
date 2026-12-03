import React, { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { DashboardLayout } from './layouts/DashboardLayout';
import { useMarketWebSocket } from './hooks/useMarketWebSocket';
import { MarketOverviewPage } from './pages/MarketOverviewPage';
import { AIPredictionPage } from './pages/AIPredictionPage';
import { MarketRegimePage } from './pages/MarketRegimePage';
import { TechnicalAnalysisPage } from './pages/TechnicalAnalysisPage';
import { VolatilityRiskPage } from './pages/VolatilityRiskPage';
import { TradingSignalsPage } from './pages/TradingSignalsPage';
import { ModelLabPage } from './pages/ModelLabPage';
import { BacktestingPage } from './pages/BacktestingPage';
import { DataExplorerPage } from './pages/DataExplorerPage';
import { SettingsPage } from './pages/SettingsPage';
import type { ModelKey, PageId, SymbolCode, TimeframeCode } from './types';

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');
  const [symbol, setSymbol] = useState<SymbolCode>('BTCUSDT');
  const [timeframe, setTimeframe] = useState<TimeframeCode>('1h');
  const [modelKey, setModelKey] = useState<ModelKey>('hybrid_lstm');

  const { wsConnected, binanceLive, livePrices } = useMarketWebSocket();

  const renderPage = () => {
    switch (activePage) {
      case 'overview':
        return (
          <MarketOverviewPage
            symbol={symbol}
            timeframe={timeframe}
            onSymbolChange={setSymbol}
            livePrices={livePrices}
          />
        );
      case 'prediction':
        return (
          <AIPredictionPage
            symbol={symbol}
            timeframe={timeframe}
            modelKey={modelKey}
            onNavigate={setActivePage}
          />
        );
      case 'regime':
        return (
          <MarketRegimePage
            symbol={symbol}
            timeframe={timeframe}
            modelKey={modelKey}
            onNavigate={setActivePage}
          />
        );
      case 'technical':
        return <TechnicalAnalysisPage symbol={symbol} timeframe={timeframe} />;
      case 'risk':
        return <VolatilityRiskPage symbol={symbol} timeframe={timeframe} modelKey={modelKey} />;
      case 'signals':
        return (
          <TradingSignalsPage
            symbol={symbol}
            timeframe={timeframe}
            modelKey={modelKey}
            onNavigate={setActivePage}
          />
        );
      case 'modellab':
        return (
          <ModelLabPage
            symbol={symbol}
            timeframe={timeframe}
            modelKey={modelKey}
            onModelChange={setModelKey}
          />
        );
      case 'backtesting':
        return (
          <BacktestingPage
            symbol={symbol}
            timeframe={timeframe}
            modelKey={modelKey}
            onNavigate={setActivePage}
          />
        );
      case 'explorer':
        return <DataExplorerPage symbol={symbol} timeframe={timeframe} />;
      case 'settings':
        return <SettingsPage />;
    }
  };

  return (
    <DashboardLayout
      activePage={activePage}
      onSelectPage={setActivePage}
      symbol={symbol}
      onSymbolChange={setSymbol}
      timeframe={timeframe}
      onTimeframeChange={setTimeframe}
      modelKey={modelKey}
      onModelChange={setModelKey}
      wsConnected={wsConnected}
      binanceLive={binanceLive}
    >
      <AnimatePresence mode="wait">
        <motion.div
          key={`${activePage}-${symbol}-${timeframe}`}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.16 }}
        >
          {renderPage()}
        </motion.div>
      </AnimatePresence>
    </DashboardLayout>
  );
}
