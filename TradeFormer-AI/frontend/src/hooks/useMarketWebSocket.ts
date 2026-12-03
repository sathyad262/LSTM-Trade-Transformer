import { useEffect, useRef, useState } from 'react';

export interface LiveTickerUpdate {
  symbol: string;
  price: number;
  change_24h_pct: number;
  high_24h: number;
  low_24h: number;
  volume_24h: number;
  quote_volume_24h: number;
  event_time?: number;
}

export function useMarketWebSocket() {
  const [wsConnected, setWsConnected] = useState(false);
  const [binanceLive, setBinanceLive] = useState(false);
  const [livePrices, setLivePrices] = useState<Record<string, LiveTickerUpdate>>({});
  const wsRef = useRef<WebSocket | null>(null);
  const retryTimer = useRef<number | null>(null);

  useEffect(() => {
    let active = true;

    const connect = () => {
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      const host = window.location.host;
      const wsUrl = `${proto}://${host}/ws/market`;
      try {
        const ws = new WebSocket(wsUrl);
        wsRef.current = ws;

        ws.onopen = () => {
          if (!active) return;
          setWsConnected(true);
        };

        ws.onmessage = (event) => {
          if (!active) return;
          try {
            const msg = JSON.parse(event.data);
            if (msg.type === 'snapshot') {
              setBinanceLive(Boolean(msg.connected_to_binance));
              if (msg.prices) setLivePrices(msg.prices);
            } else if (msg.type === 'ticker' && msg.data?.symbol) {
              setBinanceLive(true);
              setLivePrices((prev) => ({ ...prev, [msg.data.symbol]: msg.data }));
            } else if (msg.type === 'status') {
              setBinanceLive(Boolean(msg.connected_to_binance));
            }
          } catch {
            // ignore malformed frame
          }
        };

        ws.onclose = () => {
          if (!active) return;
          setWsConnected(false);
          retryTimer.current = window.setTimeout(connect, 4000);
        };

        ws.onerror = () => {
          ws.close();
        };
      } catch {
        retryTimer.current = window.setTimeout(connect, 5000);
      }
    };

    connect();
    return () => {
      active = false;
      if (retryTimer.current) clearTimeout(retryTimer.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  return { wsConnected, binanceLive, livePrices };
}
