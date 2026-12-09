import { useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import type { ComparableRow } from "../utils/compare";
import {
  normalize,
  numericDelta,
  riskTrend,
  diffSequences,
  type NumericDelta,
} from "../utils/compare";
import {
  formatLatency,
  formatTimestamp,
  formatCostUsd,
  getRiskColor,
  getRiskBg,
} from "../utils/format";

interface CompareModalProps {
  open: boolean;
  a: ComparableRow | null;
  b: ComparableRow | null;
  onClose: () => void;
}

function DeltaBadge({
  delta,
  lowerIsBetter,
  unit = "",
}: {
  delta: NumericDelta;
  lowerIsBetter: boolean;
  unit?: string;
}) {
  if (delta.diff === 0) {
    return <span className="delta-badge delta-badge--flat">· 0{unit}</span>;
  }
  const improved = lowerIsBetter ? delta.diff < 0 : delta.diff > 0;
  const sign = delta.diff > 0 ? "+" : "";
  const pct =
    delta.pctChange !== null ? ` (${delta.pctChange >= 0 ? "+" : ""}${delta.pctChange.toFixed(0)}%)` : "";
  return (
    <span
      className={`delta-badge ${improved ? "delta-badge--good" : "delta-badge--bad"}`}
    >
      {improved ? "▲" : "▼"} {sign}
      {Math.round(delta.diff * 100) / 100}
      {unit}
      {pct}
    </span>
  );
}

function RiskTrendBadge({ a, b }: { a: string; b: string }) {
  const trend = riskTrend(a, b);
  if (trend === "same") {
    return <span className="delta-badge delta-badge--flat">· same</span>;
  }
  return (
    <span
      className={`delta-badge ${trend === "better" ? "delta-badge--good" : "delta-badge--bad"}`}
    >
      {trend === "better" ? "▲" : "▼"} {trend}
    </span>
  );
}

export function CompareModal({ open, a, b, onClose }: CompareModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open || !a || !b) return null;

  const left = normalize(a);
  const right = normalize(b);

  const scoreDelta = numericDelta(left.score, right.score);
  const latencyDelta = numericDelta(left.latency_ms, right.latency_ms);
  const tokensDelta = numericDelta(left.tokens, right.tokens);
  const costDelta = numericDelta(left.cost_usd, right.cost_usd);
  const successDelta = numericDelta(left.success_rate, right.success_rate);
  // Judge delta only makes sense when BOTH sides have a parsed score; a
  // 0 from an unjudged run is not comparable to a real 7.
  const bothJudged = left.judge_parsed && right.judge_parsed;
  const judgeDelta = bothJudged
    ? numericDelta(left.judge_score, right.judge_score)
    : null;
  const seq = diffSequences(left.tool_sequence, right.tool_sequence);

  return (
    <AnimatePresence>
      <motion.div
        className="modal-backdrop"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        onClick={onClose}
        role="presentation"
      >
        <motion.div
          className="modal compare-modal"
          initial={{ opacity: 0, scale: 0.97, y: 10 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          exit={{ opacity: 0, scale: 0.97, y: 10 }}
          transition={{ duration: 0.18 }}
          onClick={(e) => e.stopPropagation()}
          role="dialog"
          aria-modal="true"
          aria-label="Compare two evaluations"
        >
          <header className="compare-modal__header">
            <h2 className="modal__title">Compare evaluations</h2>
            <button
              type="button"
              className="modal__close"
              onClick={onClose}
              aria-label="Close"
            >
              ✕
            </button>
          </header>

          <div className="compare-modal__cols">
            <section className="compare-col">
              <h3 className="compare-col__title">A · {left.persona_display_name}</h3>
              <p className="compare-col__sub mono">
                {left.timestamp ? formatTimestamp(left.timestamp) : "—"} · {left.source}
              </p>
            </section>
            <section className="compare-col">
              <h3 className="compare-col__title">B · {right.persona_display_name}</h3>
              <p className="compare-col__sub mono">
                {right.timestamp ? formatTimestamp(right.timestamp) : "—"} · {right.source}
              </p>
            </section>
          </div>

          <dl className="compare-grid">
            <div className="compare-row">
              <dt>Efficiency</dt>
              <dd className="mono">{left.score}/10</dd>
              <dd className="mono">{right.score}/10</dd>
              <dd className="compare-delta">
                <DeltaBadge delta={scoreDelta} lowerIsBetter={false} />
              </dd>
            </div>

            <div className="compare-row">
              <dt>Latency</dt>
              <dd className="mono">{formatLatency(left.latency_ms)}</dd>
              <dd className="mono">{formatLatency(right.latency_ms)}</dd>
              <dd className="compare-delta">
                <DeltaBadge delta={latencyDelta} lowerIsBetter={true} unit=" ms" />
              </dd>
            </div>

            <div className="compare-row">
              <dt>Tokens</dt>
              <dd className="mono">{left.tokens.toLocaleString()}</dd>
              <dd className="mono">{right.tokens.toLocaleString()}</dd>
              <dd className="compare-delta">
                <DeltaBadge delta={tokensDelta} lowerIsBetter={true} />
              </dd>
            </div>

            <div className="compare-row">
              <dt>Cost (USD)</dt>
              <dd className="mono" title={left.agent_model || "simulator"}>
                {formatCostUsd(left.cost_usd)}
              </dd>
              <dd className="mono" title={right.agent_model || "simulator"}>
                {formatCostUsd(right.cost_usd)}
              </dd>
              <dd className="compare-delta">
                <DeltaBadge delta={costDelta} lowerIsBetter={true} unit=" USD" />
              </dd>
            </div>

            <div className="compare-row">
              <dt>Judge score</dt>
              <dd
                className="mono"
                title={
                  left.judge_parsed
                    ? left.judge_reasoning || left.judge_model
                    : "not judged"
                }
              >
                {left.judge_parsed ? `${left.judge_score.toFixed(1)}/10` : "—"}
              </dd>
              <dd
                className="mono"
                title={
                  right.judge_parsed
                    ? right.judge_reasoning || right.judge_model
                    : "not judged"
                }
              >
                {right.judge_parsed ? `${right.judge_score.toFixed(1)}/10` : "—"}
              </dd>
              <dd className="compare-delta">
                {judgeDelta ? (
                  <DeltaBadge delta={judgeDelta} lowerIsBetter={false} />
                ) : (
                  <span
                    className="delta-badge delta-badge--flat"
                    title="Need parsed judge scores on both sides to compare"
                  >
                    · n/a
                  </span>
                )}
              </dd>
            </div>

            <div className="compare-row">
              <dt>Hallucination risk</dt>
              <dd>
                <span
                  className="risk-badge"
                  style={{ color: getRiskColor(left.risk), backgroundColor: getRiskBg(left.risk) }}
                >
                  {left.risk}
                </span>
              </dd>
              <dd>
                <span
                  className="risk-badge"
                  style={{ color: getRiskColor(right.risk), backgroundColor: getRiskBg(right.risk) }}
                >
                  {right.risk}
                </span>
              </dd>
              <dd className="compare-delta">
                <RiskTrendBadge a={left.risk} b={right.risk} />
              </dd>
            </div>

            <div className="compare-row">
              <dt>Success rate</dt>
              <dd className="mono">{(left.success_rate * 100).toFixed(0)}%</dd>
              <dd className="mono">{(right.success_rate * 100).toFixed(0)}%</dd>
              <dd className="compare-delta">
                <DeltaBadge delta={successDelta} lowerIsBetter={false} />
              </dd>
            </div>

            <div className="compare-row">
              <dt>Loop detected</dt>
              <dd className={left.loop_detected ? "val-bad" : "val-good"}>
                {left.loop_detected ? "yes" : "no"}
              </dd>
              <dd className={right.loop_detected ? "val-bad" : "val-good"}>
                {right.loop_detected ? "yes" : "no"}
              </dd>
              <dd className="compare-delta">
                {left.loop_detected === right.loop_detected ? (
                  <span className="delta-badge delta-badge--flat">· same</span>
                ) : (
                  <span
                    className={`delta-badge ${
                      !right.loop_detected ? "delta-badge--good" : "delta-badge--bad"
                    }`}
                  >
                    {right.loop_detected ? "▼ regressed" : "▲ fixed"}
                  </span>
                )}
              </dd>
            </div>

            <div className="compare-row">
              <dt>Task completed</dt>
              <dd className={left.task_completed ? "val-good" : "val-bad"}>
                {left.task_completed ? "yes" : "no"}
              </dd>
              <dd className={right.task_completed ? "val-good" : "val-bad"}>
                {right.task_completed ? "yes" : "no"}
              </dd>
              <dd />
            </div>
          </dl>

          <section className="compare-section">
            <h3 className="compare-section__title">Tool trajectory</h3>
            <div className="compare-sequence">
              {seq.map((s, i) => (
                <span
                  key={`${s.marker}-${i}-${s.tool}`}
                  className={`tool-chip tool-chip--${s.marker} mono`}
                  title={
                    s.marker === "both"
                      ? "In both runs"
                      : s.marker === "only_a"
                        ? "Only in A"
                        : "Only in B"
                  }
                >
                  {s.marker === "only_a" ? "− " : s.marker === "only_b" ? "+ " : ""}
                  {s.tool.replace("_", " ")}
                </span>
              ))}
            </div>
          </section>

          <section className="compare-section compare-section--split">
            <div>
              <h4 className="compare-section__sub">Notes · A</h4>
              <ul className="compare-notes">
                {left.notes.map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            </div>
            <div>
              <h4 className="compare-section__sub">Notes · B</h4>
              <ul className="compare-notes">
                {right.notes.map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            </div>
          </section>
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );
}
