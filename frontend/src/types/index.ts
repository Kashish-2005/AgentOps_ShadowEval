export type PersonaKey =
  | "skeptical_auditor"
  | "frustrated_consumer"
  | "power_user"
  | "naive_first_timer"
  | "adversarial_tester";

export interface PersonaInfo {
  key: string;
  display_name: string;
  description: string;
}

export interface EvaluationReport {
  task_completed: boolean;
  efficiency_score: number;
  loop_detected: boolean;
  hallucination_risk: "low" | "medium" | "high";
  total_tool_calls: number;
  success_rate: number;
  persona_name: string;
  latency_ms: number;
  notes: string[];
  risk_factors: string[];
}

export type AgentTerminatedReason =
  | ""
  | "final_answer"
  | "max_iterations"
  | "loop_detected"
  | "no_content"
  | "provider_error";

export interface RunResult {
  run_id: string;
  persona_name: string;
  persona_display_name: string;
  latency_ms: number;
  simulated_token_count: number;
  loop_detected: boolean;
  evaluation: EvaluationReport;
  tool_sequence: string[];
  // Populated only when the backend ran in real-agent mode. Zero/empty
  // fields in random mode so UI can show "agent mode on" without a flag.
  agent_mode?: boolean;
  agent_provider?: string;
  agent_model?: string;
  agent_iterations?: number;
  agent_terminated_reason?: AgentTerminatedReason;
  agent_prompt_tokens?: number;
  agent_completion_tokens?: number;
  agent_total_tokens?: number;
  agent_final_answer?: string | null;
  estimated_cost_usd?: number;
  tokens_estimated?: boolean;
  // LLM-as-judge rubric. Only set when USE_JUDGE was on at run time and
  // the judge produced a parseable response. judge_parsed=false with no
  // judge_error means "judge was never run"; judge_parsed=false WITH a
  // judge_error means "judge was called but we could not use the reply".
  judge_overall_score?: number;
  judge_dimensions?: Record<string, number>;
  judge_reasoning?: string;
  judge_model?: string;
  judge_latency_ms?: number;
  judge_cost_usd?: number;
  judge_parsed?: boolean;
  judge_error?: string | null;
  _timestamp?: string;
  _persisted?: boolean;
}

export interface EvaluationRecord {
  id: number;
  persona: string;
  persona_display_name: string;
  latency_ms: number;
  tokens: number;
  efficiency_score: number;
  loop_detected: boolean;
  hallucination_risk: string;
  task_completed: boolean;
  success_rate: number;
  tool_sequence: string[];
  notes: string[];
  risk_factors: string[];
  estimated_cost_usd?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  agent_provider?: string;
  agent_model?: string;
  judge_overall_score?: number;
  judge_dimensions?: Record<string, number>;
  judge_reasoning?: string;
  judge_model?: string;
  judge_cost_usd?: number;
  judge_parsed?: boolean;
  timestamp: string;
}

export interface DashboardStats {
  total_runs: number;
  avg_efficiency: number;
  avg_latency_ms: number;
  loop_detection_rate: number;
  risk_distribution: Record<string, number>;
  runs_by_persona: Record<string, number>;
  total_cost_usd?: number;
  avg_cost_per_run_usd?: number;
  total_tokens?: number;
  cost_by_persona?: Record<string, number>;
  cost_by_model?: Record<string, number>;
  avg_judge_score?: number;
  judge_coverage?: number;
  judge_scored_runs?: number;
  judge_total_cost_usd?: number;
  judge_score_by_persona?: Record<string, number>;
}

export type ToastType = "success" | "error" | "warning" | "info";

export interface ToastItem {
  id: string;
  message: string;
  type: ToastType;
  duration: number;
}

export interface CanaryBaseline {
  persona_key: string;
  sample_size: number;
  efficiency_median: number;
  efficiency_p25: number;
  latency_median_ms: number;
  loop_rate: number;
  reliable: boolean;
}

export interface CanaryResultEntry {
  run_id: string;
  persona_key: string;
  persona_display_name: string;
  efficiency_score: number;
  latency_ms: number;
  hallucination_risk: string;
  loop_detected: boolean;
  timestamp: string;
  regressed: boolean;
  reasons: string[];
  baseline: CanaryBaseline | null;
}

export interface CanaryStatus {
  enabled: boolean;
  interval_minutes: number;
  personas: string[];
  webhook_configured: boolean;
  running: boolean;
  next_run_at: string | null;
  last_run_at: string | null;
  last_results: CanaryResultEntry[];
}

export interface LeaderboardModel {
  provider: string;
  model: string;
  display_name: string;
}

export interface LeaderboardRow {
  model_display: string;
  model: string;
  provider: string;
  samples: number;
  avg_f1: number;
  exact_matches: number;
  exact_match_rate: number;
  avg_latency_ms: number;
  total_cost_usd: number;
  total_tokens: number;
  // null when no sample from this model had a parsed judge response.
  // Keep the discriminant in the type so the UI can distinguish "no
  // data" from "zero score" at compile time.
  avg_judge_score: number | null;
  judge_scored: number;
  judge_total_cost_usd: number;
}

export interface DatasetRunSummary {
  dataset_run_id: string;
  benchmark: string;
  n_samples: number;
  seed: number;
  models: LeaderboardModel[];
  started_at: string;
  completed_at: string;
  leaderboard: LeaderboardRow[];
}

export interface DatasetRun {
  id: string;
  benchmark: string;
  n_samples: number;
  seed: number;
  started_at: string;
  completed_at: string | null;
  models: LeaderboardModel[];
}

export type LiveEventType =
  | "hello"
  | "run.started"
  | "tool.called"
  | "tool.result"
  | "run.completed"
  | "run.failed";

export interface LiveEvent {
  type: LiveEventType;
  run_id?: string;
  persona_key?: string;
  persona_display_name?: string;
  tool_name?: string;
  status?: "success" | "error";
  execution_time_ms?: number;
  efficiency_score?: number;
  hallucination_risk?: string;
  loop_detected?: boolean;
  latency_ms?: number;
  error?: string;
  payload_preview?: string;
  timestamp: string;
  // client-only — attached when the event lands in the UI so React keys stay stable
  _key?: string;
}