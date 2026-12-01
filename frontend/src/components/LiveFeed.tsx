import { motion, AnimatePresence } from "framer-motion";
import type { LiveEvent } from "../types";
import type { LiveStatus } from "../hooks/useLiveEvents";
import { formatLatency } from "../utils/format";

interface LiveFeedProps {
  events: LiveEvent[];
  status: LiveStatus;
  onClear: () => void;
}

const typeMeta: Record<
  string,
  { label: string; tone: "info" | "ok" | "warn" | "bad" }
> = {
  "run.started": { label: "run.start", tone: "info" },
  "tool.called": { label: "tool.call", tone: "info" },
  "tool.result": { label: "tool.ok", tone: "ok" },
  "run.completed": { label: "run.done", tone: "ok" },
  "run.failed": { label: "run.fail", tone: "bad" },
  hello: { label: "hello", tone: "info" },
};

function statusDotClass(status: LiveStatus): string {
  switch (status) {
    case "open":
      return "status-dot status-dot--online";
    case "connecting":
      return "status-dot status-dot--pending";
    default:
      return "status-dot status-dot--offline";
  }
}

function statusText(status: LiveStatus): string {
  switch (status) {
    case "open":
      return "Live";
    case "connecting":
      return "Connecting";
    case "closed":
      return "Reconnecting";
    default:
      return "Idle";
  }
}

function renderBody(e: LiveEvent): string {
  switch (e.type) {
    case "run.started":
      return `${e.persona_display_name ?? e.persona_key} started`;
    case "tool.called":
      return `${e.tool_name}(…) called`;
    case "tool.result": {
      const ms =
        e.execution_time_ms !== undefined
          ? ` · ${formatLatency(e.execution_time_ms)}`
          : "";
      const status = e.status === "error" ? "error" : "ok";
      return `${e.tool_name} → ${status}${ms}`;
    }
    case "run.completed": {
      const ms =
        e.latency_ms !== undefined ? ` · ${formatLatency(e.latency_ms)}` : "";
      return `${e.persona_display_name ?? e.persona_key} · score ${
        e.efficiency_score ?? "?"
      }/10${ms}`;
    }
    case "run.failed":
      return `${e.persona_display_name ?? e.persona_key}: ${
        e.error ?? "failed"
      }`;
    case "hello":
      return "stream connected";
    default:
      return "";
  }
}

export function LiveFeed({ events, status, onClear }: LiveFeedProps) {
  return (
    <div className="card live-feed">
      <div className="live-feed__header">
        <h2 className="card__title">Live Feed</h2>
        <div className="live-feed__meta">
          <span
            className={statusDotClass(status)}
            aria-label={`Stream ${statusText(status)}`}
          />
          <span className="live-feed__status mono">{statusText(status)}</span>
          {events.length > 0 && (
            <button
              type="button"
              className="live-feed__clear"
              onClick={onClear}
              aria-label="Clear live feed"
              title="Clear live feed"
            >
              clear
            </button>
          )}
        </div>
      </div>
      {events.length === 0 ? (
        <p className="empty-hint">
          Waiting for events… run a persona to see each tool call stream in.
        </p>
      ) : (
        <ul className="live-feed__list" role="log" aria-live="polite">
          <AnimatePresence initial={false}>
            {events.map((e) => {
              const meta = typeMeta[e.type] ?? { label: e.type, tone: "info" };
              return (
                <motion.li
                  key={e._key ?? `${e.type}-${e.timestamp}`}
                  className={`live-event live-event--${meta.tone}`}
                  initial={{ opacity: 0, y: -6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.18 }}
                >
                  <span className={`live-event__tag mono tag--${meta.tone}`}>
                    {meta.label}
                  </span>
                  <span className="live-event__body">{renderBody(e)}</span>
                </motion.li>
              );
            })}
          </AnimatePresence>
        </ul>
      )}
    </div>
  );
}
