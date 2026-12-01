import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient } from "../utils/api";
import type { CanaryStatus } from "../types";

const POLL_INTERVAL_MS = 30_000;

export interface UseCanaryResult {
  status: CanaryStatus | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  runNow: () => Promise<void>;
  runningNow: boolean;
}

export function useCanary(enabled: boolean = true): UseCanaryResult {
  const [status, setStatus] = useState<CanaryStatus | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [runningNow, setRunningNow] = useState<boolean>(false);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const refresh = useCallback(async () => {
    try {
      const s = await apiClient.getCanaryStatus();
      setStatus(s);
      setError(null);
    } catch (e: unknown) {
      const msg =
        e && typeof e === "object" && "message" in e
          ? String((e as { message: unknown }).message)
          : "Canary unavailable";
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  const runNow = useCallback(async () => {
    setRunningNow(true);
    try {
      await apiClient.runCanaryNow();
      await refresh();
    } finally {
      setRunningNow(false);
    }
  }, [refresh]);

  useEffect(() => {
    if (!enabled) return;
    refresh();
    timerRef.current = setInterval(refresh, POLL_INTERVAL_MS);
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [enabled, refresh]);

  return { status, loading, error, refresh, runNow, runningNow };
}
