import type { RunResult, EvaluationRecord } from "../types";

export type ComparableRow = RunResult | EvaluationRecord;

function isRecord(r: ComparableRow): r is EvaluationRecord {
  return "id" in r && typeof (r as EvaluationRecord).id === "number";
}

export interface ComparableFields {
  id: string;
  persona_key: string;
  persona_display_name: string;
  score: number;
  latency_ms: number;
  tokens: number;
  cost_usd: number;
  agent_model: string;
  risk: string;
  loop_detected: boolean;
  task_completed: boolean;
  success_rate: number;
  tool_sequence: string[];
  notes: string[];
  risk_factors: string[];
  judge_score: number;
  judge_parsed: boolean;
  judge_model: string;
  judge_reasoning: string;
  timestamp: string;
  source: "run" | "record";
}

export function normalize(r: ComparableRow): ComparableFields {
  if (isRecord(r)) {
    return {
      id: `rec-${r.id}`,
      persona_key: r.persona,
      persona_display_name: r.persona_display_name,
      score: r.efficiency_score,
      latency_ms: r.latency_ms,
      tokens: r.tokens,
      cost_usd: r.estimated_cost_usd ?? 0,
      agent_model: r.agent_model ?? "",
      risk: r.hallucination_risk,
      loop_detected: r.loop_detected,
      task_completed: r.task_completed,
      success_rate: r.success_rate,
      tool_sequence: r.tool_sequence,
      notes: r.notes,
      risk_factors: r.risk_factors,
      judge_score: r.judge_overall_score ?? 0,
      judge_parsed: r.judge_parsed ?? false,
      judge_model: r.judge_model ?? "",
      judge_reasoning: r.judge_reasoning ?? "",
      timestamp: r.timestamp,
      source: "record",
    };
  }
  return {
    id: `run-${r.run_id}`,
    persona_key: r.persona_name,
    persona_display_name: r.persona_display_name,
    score: r.evaluation.efficiency_score,
    latency_ms: r.latency_ms,
    tokens: r.simulated_token_count,
    cost_usd: r.estimated_cost_usd ?? 0,
    agent_model: r.agent_model ?? "",
    risk: r.evaluation.hallucination_risk,
    loop_detected: r.loop_detected,
    task_completed: r.evaluation.task_completed,
    success_rate: r.evaluation.success_rate,
    tool_sequence: r.tool_sequence,
    notes: r.evaluation.notes,
    risk_factors: r.evaluation.risk_factors,
    judge_score: r.judge_overall_score ?? 0,
    judge_parsed: r.judge_parsed ?? false,
    judge_model: r.judge_model ?? "",
    judge_reasoning: r.judge_reasoning ?? "",
    timestamp: r._timestamp ?? "",
    source: "run",
  };
}

export interface NumericDelta {
  diff: number;
  pctChange: number | null;
  direction: "up" | "down" | "flat";
}

export function numericDelta(a: number, b: number): NumericDelta {
  const diff = b - a;
  const pctChange = a !== 0 ? (diff / a) * 100 : null;
  const direction = diff > 0 ? "up" : diff < 0 ? "down" : "flat";
  return { diff, pctChange, direction };
}

const RISK_ORDER: Record<string, number> = { low: 0, medium: 1, high: 2 };

export function riskTrend(a: string, b: string): "same" | "worse" | "better" {
  const av = RISK_ORDER[a] ?? 0;
  const bv = RISK_ORDER[b] ?? 0;
  if (bv > av) return "worse";
  if (bv < av) return "better";
  return "same";
}

export type SequenceMarker = "both" | "only_a" | "only_b";

export interface SequenceEntry {
  tool: string;
  marker: SequenceMarker;
}

/**
 * Produce an ordered alignment of two tool sequences. Tools shared between
 * runs (position-aware up to the shorter length) are marked "both"; extras on
 * either side are "only_a" / "only_b". This is a lightweight, deterministic
 * diff — not a full LCS — because tool sequences are short and position
 * matters for the eyeball test.
 */
export function diffSequences(a: string[], b: string[]): SequenceEntry[] {
  const out: SequenceEntry[] = [];
  const maxLen = Math.max(a.length, b.length);
  for (let i = 0; i < maxLen; i++) {
    const ai = a[i];
    const bi = b[i];
    if (ai !== undefined && bi !== undefined) {
      if (ai === bi) {
        out.push({ tool: ai, marker: "both" });
      } else {
        out.push({ tool: ai, marker: "only_a" });
        out.push({ tool: bi, marker: "only_b" });
      }
    } else if (ai !== undefined) {
      out.push({ tool: ai, marker: "only_a" });
    } else if (bi !== undefined) {
      out.push({ tool: bi, marker: "only_b" });
    }
  }
  return out;
}
