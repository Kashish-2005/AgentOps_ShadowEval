import { motion } from "framer-motion";
import type { CanaryStatus, CanaryResultEntry } from "../types";
import { formatLatency } from "../utils/format";

interface CanaryStatusProps {
  status: CanaryStatus | null;
  loading: boolean;
  error: string | null;
  onRunNow: () => void;
  runningNow: boolean;
  hasAdminKey: boolean;
  onRequestAdmin: () => void;
}

function formatRelative(iso: string | null): string {
  if (!iso) return "never";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "never";
  const diff = Date.now() - then;
  if (diff < 0) {
    const inMs = Math.abs(diff);
    const mins = Math.round(inMs / 60_000);
    if (mins < 60) return `in ${mins}m`;
    const hrs = Math.round(mins / 60);
    return `in ${hrs}h`;
  }
  const secs = Math.round(diff / 1000);
  if (secs < 60) return `${secs}s ago`;
  const mins = Math.round(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.round(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return new Date(iso).toLocaleDateString();
}

function headlineForResult(r: CanaryResultEntry): string {
  if (r.regressed) {
    return `${r.persona_display_name}: regression`;
  }
  return `${r.persona_display_name}: within baseline`;
}

export function CanaryStatusCard({
  status,
  loading,
  error,
  onRunNow,
  runningNow,
  hasAdminKey,
  onRequestAdmin,
}: CanaryStatusProps) {
  if (loading && !status) {
    return (
      <div className="canary-card canary-card--loading">
        <span className="canary-card__title">Canary</span>
        <span className="canary-card__hint">loading…</span>
      </div>
    );
  }

  if (error && !status) {
    return (
      <div className="canary-card canary-card--offline">
        <span className="canary-card__title">Canary</span>
        <span className="canary-card__hint">{error}</span>
      </div>
    );
  }

  if (!status) return null;

  const anyRegression = status.last_results.some((r) => r.regressed);
  const tone: "off" | "ok" | "warn" = !status.enabled
    ? "off"
    : anyRegression
      ? "warn"
      : "ok";

  const handleRunClick = () => {
    if (!hasAdminKey) {
      onRequestAdmin();
      return;
    }
    onRunNow();
  };

  return (
    <motion.div
      className={`canary-card canary-card--${tone}`}
      initial={{ opacity: 0, y: -8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
    >
      <div className="canary-card__left">
        <div className="canary-card__title-row">
          <span className="canary-card__dot" aria-hidden="true" />
          <span className="canary-card__title">
            Canary {status.enabled ? "active" : "disabled"}
          </span>
          {anyRegression && (
            <span className="canary-card__badge">regression</span>
          )}
        </div>
        <div className="canary-card__meta mono">
          {status.enabled
            ? `every ${status.interval_minutes}m · ${status.personas.join(", ")}`
            : "set CANARY_ENABLED=True to enable"}
          {" · last: "}
          {formatRelative(status.last_run_at)}
          {status.next_run_at ? ` · next: ${formatRelative(status.next_run_at)}` : ""}
          {status.webhook_configured ? " · webhook ✓" : ""}
        </div>
      </div>

      <div className="canary-card__right">
        {status.last_results.length > 0 && (
          <div className="canary-card__results">
            {status.last_results.slice(0, 3).map((r) => (
              <div
                key={r.run_id}
                className={`canary-card__result ${
                  r.regressed ? "canary-card__result--bad" : ""
                }`}
                title={r.reasons.join("\n")}
              >
                <span className="canary-card__result-head">
                  {headlineForResult(r)}
                </span>
                <span className="canary-card__result-sub mono">
                  score {r.efficiency_score}/10
                  {r.baseline && r.baseline.reliable
                    ? ` · baseline ${r.baseline.efficiency_median}`
                    : " · baseline pending"}
                  {" · "}
                  {formatLatency(r.latency_ms)}
                </span>
              </div>
            ))}
          </div>
        )}

        <button
          type="button"
          className="canary-card__btn"
          onClick={handleRunClick}
          disabled={runningNow || status.running}
        >
          {runningNow || status.running ? "running…" : "run now"}
        </button>
      </div>
    </motion.div>
  );
}
