import { useCallback, useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import type {
  DatasetRun,
  DatasetRunSummary,
  LeaderboardRow,
} from "../types";
import { apiClient } from "../utils/api";
import {
  formatCostUsd,
  formatLatency,
  formatTimestamp,
  formatTokens,
} from "../utils/format";

interface LeaderboardPanelProps {
  hasAdminKey: boolean;
  onRequestAdmin: () => void;
  onToast: (message: string, kind: "success" | "error" | "warning" | "info") => void;
}

export function LeaderboardPanel({
  hasAdminKey,
  onRequestAdmin,
  onToast,
}: LeaderboardPanelProps) {
  const [runs, setRuns] = useState<DatasetRun[]>([]);
  const [benchmarks, setBenchmarks] = useState<string[]>([]);
  const [activeSummary, setActiveSummary] = useState<DatasetRunSummary | null>(
    null
  );
  const [loading, setLoading] = useState(false);
  const [benchmark, setBenchmark] = useState<string>("hotpot_curated_v1");
  const [nSamples, setNSamples] = useState<number>(5);
  const [running, setRunning] = useState(false);

  const loadRuns = useCallback(async () => {
    try {
      const list = await apiClient.listDatasetRuns(25);
      setRuns(list);
      // Default to opening the most recent completed run when no run is
      // currently selected — reviewer lands on the page and sees results
      // immediately, instead of a blank panel.
      if (list.length > 0 && !activeSummary) {
        try {
          const summary = await apiClient.getLeaderboard(list[0].id);
          setActiveSummary(summary);
        } catch {
          // non-fatal — leaderboard may fail to aggregate on an empty run
        }
      }
    } catch {
      // non-fatal
    }
  }, [activeSummary]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const [list, bms] = await Promise.all([
          apiClient.listDatasetRuns(25),
          apiClient.listBenchmarks(),
        ]);
        if (cancelled) return;
        setRuns(list);
        setBenchmarks(bms);
        if (bms.length > 0 && !bms.includes(benchmark)) {
          setBenchmark(bms[0]);
        }
        if (list.length > 0) {
          try {
            const summary = await apiClient.getLeaderboard(list[0].id);
            if (!cancelled) setActiveSummary(summary);
          } catch {
            // ignore — probably an in-flight run
          }
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleRun = useCallback(async () => {
    if (!hasAdminKey) {
      onRequestAdmin();
      return;
    }
    setRunning(true);
    try {
      const summary = await apiClient.runDatasetBenchmark({
        benchmark,
        n: nSamples,
      });
      setActiveSummary(summary);
      onToast(
        `Leaderboard ready — ${summary.leaderboard.length} models on ${summary.n_samples} samples`,
        "success"
      );
      await loadRuns();
    } catch (err: unknown) {
      const msg =
        err && typeof err === "object" && "message" in err
          ? String((err as { message: unknown }).message)
          : "Benchmark run failed";
      onToast(msg, "error");
    } finally {
      setRunning(false);
    }
  }, [benchmark, nSamples, hasAdminKey, onRequestAdmin, loadRuns, onToast]);

  const handleSelectRun = useCallback(async (runId: string) => {
    try {
      const summary = await apiClient.getLeaderboard(runId);
      setActiveSummary(summary);
    } catch (err: unknown) {
      const msg =
        err && typeof err === "object" && "message" in err
          ? String((err as { message: unknown }).message)
          : "Could not load run";
      onToast(msg, "error");
    }
  }, [onToast]);

  return (
    <section className="leaderboard-panel">
      <header className="leaderboard-panel__header">
        <div>
          <h2 className="leaderboard-panel__title">Model leaderboard</h2>
          <p className="leaderboard-panel__sub">
            Pit models against a multi-hop QA benchmark. F1 breaks the tie
            between answers that are mostly right and ones that nailed it.
          </p>
        </div>
      </header>

      <div className="leaderboard-panel__controls">
        <label className="leaderboard-field">
          <span className="leaderboard-field__label">Benchmark</span>
          <select
            value={benchmark}
            onChange={(e) => setBenchmark(e.target.value)}
            disabled={running || loading}
          >
            {benchmarks.length === 0 ? (
              <option value={benchmark}>{benchmark}</option>
            ) : (
              benchmarks.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))
            )}
          </select>
        </label>
        <label className="leaderboard-field">
          <span className="leaderboard-field__label">Samples</span>
          <input
            type="number"
            min={1}
            max={25}
            value={nSamples}
            onChange={(e) =>
              setNSamples(
                Math.max(1, Math.min(25, Number(e.target.value) || 1))
              )
            }
            disabled={running}
          />
        </label>
        <button
          type="button"
          className="btn-primary btn-primary--sm"
          onClick={handleRun}
          disabled={running}
        >
          {running ? "Running…" : "Run benchmark"}
        </button>
        {runs.length > 0 && (
          <label className="leaderboard-field leaderboard-field--grow">
            <span className="leaderboard-field__label">Past runs</span>
            <select
              value={activeSummary?.dataset_run_id ?? ""}
              onChange={(e) => handleSelectRun(e.target.value)}
              disabled={running}
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.benchmark} · n={r.n_samples} ·{" "}
                  {formatTimestamp(r.started_at)}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {activeSummary && (
        <div className="leaderboard-panel__meta mono">
          Run <span className="leaderboard-panel__run-id">{activeSummary.dataset_run_id}</span>
          {" · "}
          {activeSummary.n_samples} samples
          {" · seed "}
          {activeSummary.seed}
          {" · completed "}
          {formatTimestamp(activeSummary.completed_at)}
        </div>
      )}

      <div className="leaderboard-table-wrap">
        <table className="leaderboard-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Model</th>
              <th>Provider</th>
              <th title="Token-overlap F1 vs ground truth, averaged over samples">
                F1
              </th>
              <th title="Exact-match rate vs ground truth">EM</th>
              <th title="Average judge score over samples whose judge parsed">
                Judge
              </th>
              <th>Latency</th>
              <th>Cost</th>
              <th>Tokens</th>
            </tr>
          </thead>
          <tbody>
            <AnimatePresence initial={false}>
              {activeSummary && activeSummary.leaderboard.length > 0 ? (
                activeSummary.leaderboard.map((row, i) => (
                  <LeaderboardRowView
                    key={`${activeSummary.dataset_run_id}-${row.model_display}`}
                    row={row}
                    rank={i + 1}
                  />
                ))
              ) : (
                <tr>
                  <td
                    colSpan={9}
                    style={{
                      textAlign: "center",
                      padding: "32px",
                      color: "var(--text-muted)",
                    }}
                  >
                    {loading
                      ? "Loading leaderboard…"
                      : "No leaderboard runs yet. Set your admin key and press Run benchmark."}
                  </td>
                </tr>
              )}
            </AnimatePresence>
          </tbody>
        </table>
      </div>
    </section>
  );
}

function LeaderboardRowView({
  row,
  rank,
}: {
  row: LeaderboardRow;
  rank: number;
}) {
  const f1Pct = (row.avg_f1 * 100).toFixed(1);
  const emPct = (row.exact_match_rate * 100).toFixed(0);
  const judgeText =
    row.avg_judge_score === null
      ? "—"
      : `${row.avg_judge_score.toFixed(1)} / 10`;
  const judgeTitle =
    row.avg_judge_score === null
      ? "No judge-parsed samples for this model"
      : `Averaged over ${row.judge_scored} judge-parsed sample(s)`;
  return (
    <motion.tr
      initial={{ opacity: 0, y: 4 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.15 }}
    >
      <td className="mono">{rank}</td>
      <td className="leaderboard-table__model">
        <strong>{row.model_display}</strong>
        <span className="leaderboard-table__model-id mono">{row.model}</span>
      </td>
      <td>{row.provider}</td>
      <td className="mono">
        <strong>{f1Pct}%</strong>
      </td>
      <td className="mono">
        {row.exact_matches} / {row.samples}
        <span className="leaderboard-table__dim"> · {emPct}%</span>
      </td>
      <td className="mono" title={judgeTitle}>
        {judgeText}
      </td>
      <td className="mono">{formatLatency(row.avg_latency_ms)}</td>
      <td className="mono">{formatCostUsd(row.total_cost_usd)}</td>
      <td className="mono">{formatTokens(row.total_tokens)}</td>
    </motion.tr>
  );
}
