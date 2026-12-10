import { useState, useEffect, useCallback, useMemo } from "react";
import { Header } from "./components/Header";
import { StatCard } from "./components/StatCard";
import { PersonaForm } from "./components/PersonaForm";
import { LiveFeed } from "./components/LiveFeed";
import { MetricsChart } from "./components/MetricsChart";
import { ResultsTable } from "./components/ResultsTable";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { ToastContainer } from "./components/Toast";
import { AdminKeyModal } from "./components/AdminKeyModal";
import { CanaryStatusCard } from "./components/CanaryStatus";
import { CompareModal } from "./components/CompareModal";
import { LeaderboardPanel } from "./components/LeaderboardPanel";
import type { ComparableRow } from "./utils/compare";
import { useToast } from "./hooks/useToast";
import { useTheme } from "./hooks/useTheme";
import { useLiveEvents } from "./hooks/useLiveEvents";
import { useCanary } from "./hooks/useCanary";
import {
  apiClient,
  getAdminKey,
  setAdminKey,
  clearAdminKey,
} from "./utils/api";
import { formatLatency, formatCostUsd, formatTokens } from "./utils/format";
import type {
  RunResult,
  EvaluationRecord,
  PersonaInfo,
  DashboardStats,
} from "./types";

export default function App() {
  const [results, setResults] = useState<RunResult[]>([]);
  const [history, setHistory] = useState<EvaluationRecord[]>([]);
  const [personas, setPersonas] = useState<PersonaInfo[]>([]);
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(false);
  const [initializing, setInitializing] = useState(true);
  const [backendOnline, setBackendOnline] = useState(false);
  const [adminOpen, setAdminOpen] = useState(false);
  const [hasAdminKey, setHasAdminKey] = useState<boolean>(() => !!getAdminKey());
  const [comparePair, setComparePair] = useState<{ a: ComparableRow; b: ComparableRow } | null>(null);
  const { toasts, showToast, dismissToast } = useToast();
  const { theme, toggle: toggleTheme } = useTheme();
  const {
    events: liveEvents,
    status: liveStatus,
    clear: clearLiveEvents,
  } = useLiveEvents(true);
  const {
    status: canaryStatus,
    loading: canaryLoading,
    error: canaryError,
    runNow: runCanaryNow,
    runningNow: canaryRunningNow,
  } = useCanary(true);

  const refreshStats = useCallback(async () => {
    try {
      const s = await apiClient.getStats();
      setStats(s);
    } catch {
      // non-critical
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function init() {
      const online = await apiClient.checkHealth();
      if (cancelled) return;
      setBackendOnline(online);

      const settled = await Promise.allSettled([
        apiClient.getPersonas(),
        apiClient.getHistory(),
        apiClient.getStats(),
      ]);
      if (cancelled) return;

      if (settled[0].status === "fulfilled") setPersonas(settled[0].value);
      else showToast("Could not load personas", "error");

      if (settled[1].status === "fulfilled") setHistory(settled[1].value);
      else showToast("Could not load history", "warning");

      if (settled[2].status === "fulfilled") setStats(settled[2].value);

      setInitializing(false);
    }
    init();
    return () => {
      cancelled = true;
    };
  }, [showToast]);

  const handleResult = useCallback(
    (result: RunResult) => {
      const stamped: RunResult = {
        ...result,
        _timestamp: new Date().toISOString(),
        _persisted: true,
      };
      setResults((prev) => [stamped, ...prev]);
      showToast(
        `${result.persona_display_name} — score ${result.evaluation.efficiency_score}/10`,
        "success"
      );
      refreshStats();
    },
    [showToast, refreshStats]
  );

  const handleBatchResult = useCallback(
    (batchResults: RunResult[]) => {
      const stamped = batchResults.map((r) => ({
        ...r,
        _timestamp: new Date().toISOString(),
        _persisted: true,
      }));
      setResults((prev) => [...stamped, ...prev]);
      showToast(
        `Batch complete — ${batchResults.length} evaluations`,
        "success"
      );
      refreshStats();
    },
    [showToast, refreshStats]
  );

  const handleDelete = useCallback(
    async (id: number) => {
      if (!getAdminKey()) {
        showToast("Admin key required — open the admin panel", "warning");
        setAdminOpen(true);
        return;
      }
      try {
        const { deleted } = await apiClient.deleteEvaluation(id);
        if (deleted) {
          setHistory((prev) => prev.filter((r) => r.id !== id));
          showToast("Record deleted", "warning");
          refreshStats();
        } else {
          showToast("Record not found", "warning");
        }
      } catch (err: unknown) {
        const msg =
          err && typeof err === "object" && "message" in err
            ? String((err as { message: unknown }).message)
            : "Delete failed";
        showToast(msg, "error");
      }
    },
    [showToast, refreshStats]
  );

  const totalRuns =
    stats?.total_runs ?? results.length + history.length;

  const statCards = [
    {
      label: "Total Runs",
      value: totalRuns,
      icon: "⚡",
      index: 0,
    },
    {
      label: "Avg Efficiency",
      value: stats ? stats.avg_efficiency.toFixed(1) : "—",
      unit: "/ 10",
      icon: "📊",
      index: 1,
    },
    {
      label: "Avg Latency",
      value: stats ? formatLatency(stats.avg_latency_ms) : "—",
      icon: "⏱",
      index: 2,
    },
    {
      label: "Loop Rate",
      value: stats ? `${(stats.loop_detection_rate * 100).toFixed(0)}%` : "—",
      icon: "🔄",
      highlight: stats ? stats.loop_detection_rate > 0.3 : false,
      index: 3,
    },
    {
      label: "Total Cost",
      value: stats ? formatCostUsd(stats.total_cost_usd) : "—",
      icon: "$",
      index: 4,
    },
    {
      label: "Total Tokens",
      value: stats ? formatTokens(stats.total_tokens) : "—",
      icon: "T",
      index: 5,
    },
    {
      // Judge coverage is more honest than raw score when few runs are
      // scored. Show the score in the main slot; put coverage underneath.
      label: "Avg Judge Score",
      value:
        stats && stats.judge_scored_runs && stats.judge_scored_runs > 0
          ? (stats.avg_judge_score ?? 0).toFixed(1)
          : "—",
      unit: stats?.judge_scored_runs ? "/ 10" : "",
      icon: "J",
      index: 6,
    },
  ];

  const allRows = useMemo(() => [...results, ...history], [results, history]);

  return (
    <div className="app-shell">
      <Header
        runCount={totalRuns}
        backendOnline={backendOnline}
        theme={theme}
        onToggleTheme={toggleTheme}
        onOpenAdmin={() => setAdminOpen(true)}
        hasAdminKey={hasAdminKey}
      />

      <main className="main-content" id="main">
        <CanaryStatusCard
          status={canaryStatus}
          loading={canaryLoading}
          error={canaryError}
          onRunNow={async () => {
            try {
              await runCanaryNow();
              showToast("Canary run complete", "success");
            } catch (err: unknown) {
              const msg =
                err && typeof err === "object" && "message" in err
                  ? String((err as { message: unknown }).message)
                  : "Canary run failed";
              showToast(msg, "error");
            }
          }}
          runningNow={canaryRunningNow}
          hasAdminKey={hasAdminKey}
          onRequestAdmin={() => {
            showToast("Admin key required to run canary", "warning");
            setAdminOpen(true);
          }}
        />

        <div className="stats-grid">
          {statCards.map((c) => (
            <StatCard key={c.label} {...c} loading={initializing} />
          ))}
        </div>

        <div className="form-row">
          <div className="form-col">
            <PersonaForm
              personas={personas}
              loading={loading}
              onResult={handleResult}
              onBatchResult={handleBatchResult}
              onError={(msg) => showToast(msg, "error")}
              onLoadingChange={setLoading}
            />
          </div>
          <div className="live-col">
            <LiveFeed
              events={liveEvents}
              status={liveStatus}
              onClear={clearLiveEvents}
            />
          </div>
        </div>

        <ErrorBoundary>
          <MetricsChart results={allRows} />
        </ErrorBoundary>

        <ErrorBoundary>
          <ResultsTable
            results={allRows}
            onDelete={handleDelete}
            onCompare={(a, b) => setComparePair({ a, b })}
          />
        </ErrorBoundary>

        <ErrorBoundary>
          <LeaderboardPanel
            hasAdminKey={hasAdminKey}
            onRequestAdmin={() => {
              showToast("Admin key required to run benchmark", "warning");
              setAdminOpen(true);
            }}
            onToast={showToast}
          />
        </ErrorBoundary>
      </main>

      <footer className="app-footer">
        <span className="app-footer__text">
          AgentOps-ShadowEval · Persona-driven agent evaluation
        </span>
        <a
          className="app-footer__link"
          href="https://github.com/Kashish-2005/AgentOps_ShadowEval"
          target="_blank"
          rel="noreferrer noopener"
        >
          GitHub ↗
        </a>
      </footer>

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />

      <CompareModal
        open={!!comparePair}
        a={comparePair?.a ?? null}
        b={comparePair?.b ?? null}
        onClose={() => setComparePair(null)}
      />

      <AdminKeyModal
        open={adminOpen}
        onClose={() => setAdminOpen(false)}
        onSave={(k) => {
          setAdminKey(k);
          setHasAdminKey(true);
          showToast("Admin key saved for this session", "success");
        }}
        onClear={() => {
          clearAdminKey();
          setHasAdminKey(false);
          showToast("Admin session cleared", "info");
        }}
        hasExistingKey={hasAdminKey}
      />
    </div>
  );
}
