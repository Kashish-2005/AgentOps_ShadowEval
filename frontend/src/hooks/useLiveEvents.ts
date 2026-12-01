import { useEffect, useRef, useState, useCallback } from "react";
import type { LiveEvent } from "../types";

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
const MAX_BUFFER = 40;

function toWsUrl(base: string, path: string): string {
  try {
    const url = new URL(path, base);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    return url.toString();
  } catch {
    const scheme = base.startsWith("https") ? "wss" : "ws";
    const host = base.replace(/^https?:\/\//, "");
    return `${scheme}://${host}${path}`;
  }
}

export type LiveStatus = "idle" | "connecting" | "open" | "closed";

export interface UseLiveEventsResult {
  events: LiveEvent[];
  status: LiveStatus;
  clear: () => void;
}

/**
 * Subscribes to the backend /ws/live channel and buffers the most recent
 * MAX_BUFFER events. Reconnects with exponential backoff on disconnect.
 */
export function useLiveEvents(enabled: boolean = true): UseLiveEventsResult {
  const [events, setEvents] = useState<LiveEvent[]>([]);
  const [status, setStatus] = useState<LiveStatus>("idle");
  const socketRef = useRef<WebSocket | null>(null);
  const retryRef = useRef<number>(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const seqRef = useRef<number>(0);

  const clear = useCallback(() => setEvents([]), []);

  useEffect(() => {
    if (!enabled) {
      setStatus("idle");
      return;
    }

    let disposed = false;

    const connect = (): void => {
      if (disposed) return;
      setStatus("connecting");
      const url = toWsUrl(BASE_URL, "/ws/live");
      let ws: WebSocket;
      try {
        ws = new WebSocket(url);
      } catch {
        scheduleReconnect();
        return;
      }
      socketRef.current = ws;

      ws.onopen = () => {
        retryRef.current = 0;
        setStatus("open");
      };

      ws.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data) as LiveEvent;
          if (!parsed.type) return;
          seqRef.current += 1;
          const tagged: LiveEvent = {
            ...parsed,
            _key: `${parsed.timestamp ?? Date.now()}-${seqRef.current}`,
          };
          setEvents((prev) => {
            const next = [tagged, ...prev];
            return next.length > MAX_BUFFER ? next.slice(0, MAX_BUFFER) : next;
          });
        } catch {
          // ignore unparseable frames
        }
      };

      ws.onerror = () => {
        // onclose will handle reconnect
      };

      ws.onclose = () => {
        socketRef.current = null;
        if (disposed) return;
        setStatus("closed");
        scheduleReconnect();
      };
    };

    const scheduleReconnect = (): void => {
      retryRef.current += 1;
      const delay = Math.min(1000 * 2 ** (retryRef.current - 1), 15000);
      timerRef.current = setTimeout(connect, delay);
    };

    connect();

    return () => {
      disposed = true;
      if (timerRef.current) clearTimeout(timerRef.current);
      const ws = socketRef.current;
      if (ws && ws.readyState === WebSocket.OPEN) ws.close();
      socketRef.current = null;
    };
  }, [enabled]);

  return { events, status, clear };
}
