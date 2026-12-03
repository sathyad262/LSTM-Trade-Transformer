import React, { useEffect, useRef } from 'react';
import { createChart, ColorType, UTCTimestamp } from 'lightweight-charts';
import type { CandleRecord } from '../types';

interface OverlayConfig {
  sma20?: boolean;
  sma50?: boolean;
  ema9?: boolean;
  ema21?: boolean;
  ema50?: boolean;
  ema200?: boolean;
  bollinger?: boolean;
  vwap?: boolean;
  volume?: boolean;
}

interface CandlestickChartProps {
  candles: CandleRecord[];
  height?: number;
  overlays?: OverlayConfig;
}

export const CandlestickChart: React.FC<CandlestickChartProps> = ({
  candles,
  height = 380,
  overlays = { ema9: true, ema21: true, volume: true },
}) => {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || candles.length === 0) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height,
      layout: {
        background: { type: ColorType.Solid, color: '#0b1222' },
        textColor: '#94a3b8',
        fontFamily: 'JetBrains Mono, monospace',
      },
      grid: {
        vertLines: { color: 'rgba(30, 41, 59, 0.45)' },
        horzLines: { color: 'rgba(30, 41, 59, 0.45)' },
      },
      crosshair: {
        vertLine: { color: '#38bdf8', width: 1 },
        horzLine: { color: '#38bdf8', width: 1 },
      },
      timeScale: {
        borderColor: '#1e293b',
        timeVisible: true,
        secondsVisible: false,
      },
      rightPriceScale: {
        borderColor: '#1e293b',
      },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#10b981',
      downColor: '#f43f5e',
      borderVisible: false,
      wickUpColor: '#10b981',
      wickDownColor: '#f43f5e',
    });

    const sorted = [...candles].sort((a, b) => a.open_time - b.open_time);
    const dedup: CandleRecord[] = [];
    let lastSec = -1;
    for (const c of sorted) {
      const sec = Math.floor(c.open_time / 1000);
      if (sec > lastSec) {
        dedup.push(c);
        lastSec = sec;
      }
    }

    candleSeries.setData(
      dedup.map((c) => ({
        time: Math.floor(c.open_time / 1000) as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );

    const addLine = (key: keyof CandleRecord, color: string, lineWidth: 1 | 2 = 1) => {
      const pts = dedup
        .filter((c) => c[key] !== null && c[key] !== undefined && Number.isFinite(Number(c[key])))
        .map((c) => ({
          time: Math.floor(c.open_time / 1000) as UTCTimestamp,
          value: Number(c[key]),
        }));
      if (pts.length > 0) {
        const series = chart.addLineSeries({
          color,
          lineWidth,
          priceLineVisible: false,
          lastValueVisible: false,
        });
        series.setData(pts);
      }
    };

    if (overlays.sma20) addLine('sma_20', '#facc15', 1);
    if (overlays.sma50) addLine('sma_50', '#fb923c', 1);
    if (overlays.ema9) addLine('ema_9', '#38bdf8', 2);
    if (overlays.ema21) addLine('ema_21', '#a78bfa', 2);
    if (overlays.ema50) addLine('ema_50', '#f472b6', 1);
    if (overlays.ema200) addLine('ema_200', '#e2e8f0', 2);
    if (overlays.vwap) addLine('vwap', '#2dd4bf', 1);
    if (overlays.bollinger) {
      addLine('bb_upper', 'rgba(148, 163, 184, 0.7)', 1);
      addLine('bb_lower', 'rgba(148, 163, 184, 0.7)', 1);
    }

    if (overlays.volume) {
      const volSeries = chart.addHistogramSeries({
        priceFormat: { type: 'volume' },
        priceScaleId: '',
      });
      volSeries.priceScale().applyOptions({
        scaleMargins: { top: 0.82, bottom: 0 },
      });
      volSeries.setData(
        dedup.map((c) => ({
          time: Math.floor(c.open_time / 1000) as UTCTimestamp,
          value: c.volume,
          color: c.close >= c.open ? 'rgba(16, 185, 129, 0.30)' : 'rgba(244, 63, 94, 0.30)',
        }))
      );
    }

    chart.timeScale().fitContent();

    const handleResize = () => {
      if (containerRef.current) {
        chart.applyOptions({ width: containerRef.current.clientWidth });
      }
    };
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
      chart.remove();
    };
  }, [candles, height, JSON.stringify(overlays)]);

  return (
    <div
      ref={containerRef}
      className="w-full rounded-lg overflow-hidden border border-slate-800/80 bg-[#0b1222]"
      style={{ minHeight: height }}
    />
  );
};
