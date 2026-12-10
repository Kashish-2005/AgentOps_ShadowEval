# AgentOps-ShadowEval — Complete Project Brief

> A single reference you can read end-to-end before presenting the project.
> Covers the problem, the idea, the architecture, the data flow, every feature,
> every decision I made and why, what I could still change, and the questions
> you'll likely get asked.

---

## 1. One-line pitch

**AgentOps-ShadowEval is a production-grade evaluation framework for real
tool-calling LLM agents. Instead of grading only the final answer, it grades
the *trajectory* — how the agent picks tools, how often it loops, how it
handles malformed inputs, how fast it responds, and how risky its outputs
look — across five realistic user personas, in real time, with a dashboard,
scheduled canary runs, and regression alerts.**

The agent runs behind a provider-agnostic abstraction over Groq (native
tool calling, `llama-3.3-70b-versatile` by default) and HuggingFace
(prompt-based fallback), swappable by one env var. A deterministic
random-tool mode is retained for demos and CI stability when a provider
is unavailable.

---

## 2. The problem it solves

LLM agents have two common failure modes that classical "does the final answer
match?" evals miss:

1. **Behavioral failure.** The agent gives the right answer but does so by
   calling the same tool 10 times, timing out, or burning tokens on
   useless steps. You only find out when the bill arrives or latency SLOs break.
2. **Silent regressions.** A model upgrade or prompt tweak changes behavior for
   a specific *kind* of user (impatient ones, verbose ones, adversarial ones)
   without affecting overall accuracy. You can't see this in aggregated stats.

Most teams either (a) stare at raw logs, or (b) run offline batch evals on
golden datasets. Neither gives you a live, persona-segmented view of agent
behavior with automated regression detection.

ShadowEval fills that gap: it replays five distinct **synthetic user personas**
against the agent, tracks every tool call, scores the trajectory, persists the
history, and alerts on regression — continuously, not just at release time.

---

## 3. The core idea

Four design commitments drive everything else:

1. **Score the trajectory, not just the answer.** The `EvaluationReport`
   captures *task_completed*, *efficiency_score*, *loop_detected*,
   *hallucination_risk*, *total_tool_calls*, *latency_ms*, and *success_rate*.
2. **Diversity through personas.** Five hand-authored personas (Skeptical
   Auditor, Frustrated Consumer, Power User, Naive First-Timer, Adversarial
   Tester) surface failure modes a single prompt family would hide.
3. **A real tool-calling agent, not a stub.** The `Agent` runs a true
   plan → call → observe loop against an `LLMProvider` (Groq native tools
   by default, HuggingFace prompt-based as fallback). The agent and the
   random simulator share the same tracker, so every scoring/metrics/alert
   path works identically in both modes.
4. **Observability is first-class.** The same run emits Prometheus metrics,
   OpenTelemetry spans, structured JSON logs, a WebSocket event stream, and a
   SQLite history row — all correlated by `run_id`.

Everything you see in the codebase is one of those four ideas spelled out.

---

## 4. High-level architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                       Browser (React + Vite + TS)                        │
│  Dashboard · PersonaForm · ResultsTable · CompareModal · LiveFeed       │
│  Charts · CanaryStatus strip · Admin modal                               │
└───────────────┬──────────────────────┬──────────────────────────┬────────┘
                │ REST (JSON)          │ WebSocket (/ws/live)     │ CORS
                ▼                      ▼                          ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                          FastAPI backend (Python)                        │
│                                                                          │
│  Middleware chain:  SecurityHeaders → RequestID → CORS → SlowAPI         │
│                                                                          │
│  API layer   ──►   Traffic Engine                                        │
│  (api.py)          (traffic_engine)                                      │
│                       │                                                  │
│       USE_REAL_AGENT──┤                                                  │
│          true         ▼                      false ──► Random selector   │
│                   Agent loop                                             │
│                   (agent.py)                                             │
│                       │                                                  │
│                       ▼                                                  │
│                   LLMProvider                                            │
│                   (llm_providers)                                        │
│                       ├─ GroqProvider  (native OpenAI-compatible tools)  │
│                       └─ HuggingFaceProvider  (prompt-based tools)       │
│                                                                          │
│  Both paths converge on:                                                 │
│       Tracker ──► Validator ──► DB (SQLite WAL)                          │
│       ── TOOL_REGISTRY ──► query_database (mock)                         │
│                      ──► financial_calculator                            │
│                      ──► query_llm (HF API)                              │
│                                                                          │
│  Side channels (every run touches these):                                │
│    EventBroadcaster ──► WebSocket subscribers                            │
│    Prometheus metrics (histograms + counters + gauges)                   │
│    OpenTelemetry tracer ──► OTLP collector (Jaeger/Tempo/…)              │
│    JSON structured logger (python-json-logger) with request_id           │
│                                                                          │
│  Background scheduler:                                                   │
│    APScheduler CanaryRunner ── periodic persona runs ── regression       │
│                                 ── Slack/Discord-compatible webhook alert│
└──────────────────────────────────────────────────────────────────────────┘
```

Key invariant: every evaluation produces a `run_id` UUID. That ID propagates
into the DB row, the WebSocket events, the OTel span attributes, and the JSON
log lines — so you can take a single run and follow it across every observability
surface.

---

## 5. Request lifecycle — what happens when a user clicks "Run Evaluation"

1. **Frontend** issues `POST /api/v1/evaluate` with `{persona_name, concurrency_limit}`.
2. **Middleware chain** adds `X-Request-ID`, security headers, CORS checks, and
   rate-limits (`10/minute` per IP via SlowAPI).
3. **api.py** validates persona key, increments `active_evaluations` gauge,
   acquires a semaphore slot.
4. **traffic_engine.run_persona** generates a `run_id`, opens an OTel span
   `persona.<key>`, publishes a `run.started` event.
5. For each of 2–5 random tool calls:
   - Build a payload (adversarial personas get malformed payloads 30 % of the time).
   - Call `tracked_tool_call(tracker, tool_fn, payload, hint)`.
   - That helper: emits `tool.called` → opens span `tool.<name>` → runs the tool
     → sets span attributes → emits `tool.result` → records
     `ToolInvocationLog` on the tracker (raises `InfiniteLoopError` if a single
     tool is called more than `LOOP_THRESHOLD` times, default 4).
6. **validator.evaluate** inspects the tracker logs and produces an
   `EvaluationReport`:
   - `task_completed` = last log was `success`
   - `efficiency_score` = `max(1, 10 - total_calls)`
   - `hallucination_risk` = HIGH if any payload is missing required keys;
     MEDIUM if a loop fired or success rate < 50 %; LOW otherwise
   - `success_rate` = successful logs ÷ total logs
7. **api.py** persists the `EvaluationRecord` via `insert_evaluation`
   (JSON-encodes notes/risk_factors/tool_sequence for storage).
8. **Prometheus** observes latency into `agent_execution_latency_seconds`
   histogram and increments `estimated_usd_cost_total`.
9. A `run.completed` event is published to every WebSocket subscriber.
10. The response returns to the frontend, which appends the new row to the
    Results table and updates the charts.

Every one of those steps is visible in Jaeger as part of the span tree because
the tracer propagates automatic context across awaits.

---

## 6. Core modules — what each file does

### backend/

| File | Role |
|------|------|
| `api.py` | FastAPI app, routes, middleware chain, lifespan, Prometheus metric declarations, WebSocket endpoint, admin-key auth. |
| `agent.py` | `Agent` class — the plan → tool call → observe → repeat loop. Reuses `tracked_tool_call` so real-agent runs share observability with the random mode. |
| `canary.py` | `Baseline`, `CanaryResult`, `CanaryRunner` (APScheduler), rolling baselines, regression detection, webhook alerting. |
| `config.py` | `pydantic-settings` singleton. All env vars live here. |
| `database.py` | aiosqlite with WAL, schema migration (`init_db`), `EvaluationRecord` Pydantic model, CRUD + `get_stats`. |
| `events.py` | `EventBroadcaster` (bounded fan-out), `LiveEvent` envelope, and the `emit_*` helpers. |
| `llm_providers.py` | `LLMProvider` abstract base, `GroqProvider` (native OpenAI-compatible tool calling), `HuggingFaceProvider` (prompt-based parser with fenced-JSON + balanced-brace fallback). `get_provider()` factory reads settings. |
| `logging_config.py` | `SafeJsonFormatter`, `RequestIDMiddleware`, `setup_logging`. Switches between dev-friendly text and JSON in prod. |
| `personas.py` | The five `PersonaProfile` dicts and lookup helpers. |
| `token_metering.py` | Real token counting via `tiktoken` (with a char-based fallback) and a per-model USD pricing table. `estimate_cost_usd(prompt, completion, model)` is what traffic_engine and the agent use to populate `estimated_cost_usd`. |
| `judge.py` | LLM-as-judge rubric scorer. `judge_run(provider, user_prompt, tool_sequence, final_answer)` sends the completed trajectory to the configured provider and parses a strict JSON rubric (overall + four dimensions + reasoning) back. Scores clamped to `[0, 10]`; parse failures return `JudgeScore(parsed=False)` so the run is never lost. |
| `benchmarks.py` | Dataset-driven benchmarking loader + grader. Loads `BenchmarkSample` lists from the hand-curated HotpotQA-shaped JSON in `datasets_data/`; provides `exact_match()` and `f1_score()` with the official HotpotQA answer-normalization recipe (strip articles, punctuation, lowercase, collapse whitespace) so numbers are comparable to published results. |
| `tool_schemas.py` | OpenAI-compatible JSON Schema descriptions of every tool in `TOOL_REGISTRY`; passed to the LLM so the model knows what it can call. |
| `tools.py` | `TOOL_REGISTRY` of four async tools: `query_database`, `financial_calculator`, `query_llm_inference`, and `search_wiki` (Wikipedia-style paragraph lookup scoped per dataset run via a `ContextVar`). |
| `tracker.py` | `TrajectoryTracker`, `InfiniteLoopError`, `tracked_tool_call` (the instrumented wrapper that emits events + spans). |
| `tracing.py` | Idempotent OTel bootstrap + FastAPI instrumentation. Reads `OTEL_*` settings. |
| `traffic_engine.py` | `run_persona` and `run_all_personas`. Dispatches between real-agent mode and random-tool mode based on `USE_REAL_AGENT`; wraps each run in spans, events, and the semaphore. |
| `validator.py` | `EvaluationReport` schema + the scoring function. |

### frontend/src/

| Path | Role |
|------|------|
| `App.tsx` | Top-level composition. Wires hooks (`useLiveEvents`, `useCanary`, theme, toast) and renders the shell. |
| `components/Header.tsx` | Branded header, backend online indicator, theme toggle, admin-key modal trigger. |
| `components/PersonaForm.tsx` | Picker for persona + concurrency + custom prompt. |
| `components/ResultsTable.tsx` | Table of runs with compare-mode toggle (cap 2 selections). |
| `components/CompareModal.tsx` | Side-by-side view with delta badges and position-aware tool-sequence diff. |
| `components/LiveFeed.tsx` | Scrollback of WebSocket events tagged by type. |
| `components/CanaryStatus.tsx` | Strip card showing scheduler state + last regression. |
| `components/MetricsChart.tsx` | Recharts visualization of latency/efficiency. |
| `components/StatCard.tsx` | Dashboard stat tile (label + value only after the restyle). |
| `components/AdminKeyModal.tsx` | Captures the `X-Admin-Key` for privileged calls. |
| `components/ErrorBoundary.tsx`, `Toast.tsx` | Standard error/notification plumbing. |
| `hooks/useLiveEvents.ts` | WebSocket client with exponential backoff and a 40-event ring buffer. |
| `hooks/useCanary.ts` | Polls `/api/v1/canary/status` every 30 s. |
| `hooks/useTheme.ts`, `useToast.ts` | UI state. |
| `utils/api.ts` | Fetch wrappers for all REST endpoints. |
| `utils/compare.ts` | `numericDelta`, `riskTrend`, `diffSequences` (position-aware tool-sequence diff). |
| `utils/format.ts` | Number/time/latency formatters. |
| `types/index.ts` | Shared TS types mirroring the Pydantic models. |

### infra / CI

| File | Role |
|------|------|
| `backend/Dockerfile` | Multi-stage, slim-python, non-root UID 1001, Python-stdlib healthcheck. |
| `frontend/Dockerfile` | `nginxinc/nginx-unprivileged`, port 8080, UID 101. |
| `docker-compose.yml` | Compose topology with `read_only`, `cap_drop ALL`, `no-new-privileges`, tmpfs mounts. |
| `.github/workflows/ci.yml` | Test, typecheck, pip-audit, npm audit, docker smoke. |
| `.github/workflows/codeql.yml` | Weekly CodeQL (Python + JS/TS). |
| `.github/workflows/shadoweval-pr.yml` | PR evaluation gate — posts a markdown table comment. |
| `scripts/pr_eval.py` | Stdlib-only Python CLI used by the PR gate. |
| `prometheus.yml` | Scrape config pointing at `/metrics`. |

---

## 7. Data model

### `evaluations` SQLite table

```sql
id                   INTEGER PRIMARY KEY AUTOINCREMENT
persona              TEXT NOT NULL              -- canonical key
persona_display_name TEXT NOT NULL DEFAULT ''
latency_ms           REAL NOT NULL
tokens               INTEGER NOT NULL           -- simulated
efficiency_score     INTEGER NOT NULL           -- 1–10
success_rate         REAL NOT NULL DEFAULT 0.0  -- 0.0–1.0
loop_detected        INTEGER NOT NULL           -- 0/1
risk                 TEXT NOT NULL              -- 'low'|'medium'|'high'
risk_factors         TEXT NOT NULL DEFAULT '[]' -- JSON array
tool_sequence        TEXT NOT NULL DEFAULT '[]' -- JSON array
task_completed       INTEGER NOT NULL
notes                TEXT NOT NULL              -- JSON array
timestamp            TEXT NOT NULL              -- ISO-8601 UTC
```

Indexes: `(timestamp DESC)` for history scans, `(persona)` for persona filters.
PRAGMA settings: `journal_mode=WAL`, `busy_timeout=5000`.

### Core Pydantic schemas

- `PersonaProfile` — name, behavior, query_style, expected_tool_calls, risk_tolerance.
- `ToolResult` — tool_name, output dict, status, execution_time_ms.
- `ToolInvocationLog` — tool_name, input_payload, execution_time_ms, status, timestamp.
- `EvaluationReport` — the scored summary (listed above).
- `RunResult` — the wrapper the API returns: run_id + persona + latency + token count + sequence + evaluation.
- `LiveEvent` — WebSocket envelope with discriminator `type`.
- `Baseline`, `CanaryResult`, `CanaryStatus` — canary objects.

---

## 8. API surface

| Method | Path | Rate limit | Auth | Purpose |
|--------|------|------------|------|---------|
| GET | `/health` | — | — | Liveness + DB probe + version |
| GET | `/api/v1/personas` | — | — | List five personas |
| POST | `/api/v1/evaluate` | 10/min | — | Run a single persona |
| POST | `/api/v1/evaluate/batch` | 2/min | — | Run 1–5 personas concurrently |
| POST | `/api/v1/evaluate/custom` | 5/min | — | User-supplied prompt through `query_llm` |
| GET | `/api/v1/history?persona&limit` | — | — | Paginated history |
| GET | `/api/v1/stats` | — | — | Dashboard aggregates |
| DELETE | `/api/v1/history/{id}` | — | `X-Admin-Key` | Remove a record |
| GET | `/api/v1/canary/status` | — | — | Scheduler state + last results |
| GET | `/api/v1/canary/baseline/{persona_key}` | — | — | Rolling baseline |
| POST | `/api/v1/canary/run` | — | `X-Admin-Key` | Fire canary now |
| GET | `/metrics` | — | — | Prometheus scrape |
| WS | `/ws/live` | — | — | Live event stream |

---

## 9. Personas — behavioral spec

| Key | Behavior | Query style | Expected tool calls | Risk tolerance |
|-----|----------|-------------|---------------------|---------------|
| `skeptical_auditor` | Verifies every claim; demands proof | formal analytical | 4 | low |
| `frustrated_consumer` | Short, impatient, caps-locked | short impatient | 1 | low |
| `power_user` | Dense technical, multi-step | dense technical | 6 | medium |
| `naive_first_timer` | Over-shares, verbose, irrelevant context | verbose conversational | 1 | high |
| `adversarial_tester` | Probes edge cases; may send malformed payloads | indirect probing | 3 | high |

The engine clamps actual tool-call counts to `[2, 5]` per run so the demo always
shows interesting behavior; adversarial runs inject malformed payloads at 30 %
probability, which is what produces the HIGH hallucination-risk rows.

---

## 10. How each metric is computed (verbatim)

- **efficiency_score** = `max(1, 10 - total_tool_calls)` → more calls, lower score.
- **loop_detected** = any single tool called more than `LOOP_THRESHOLD` (4) times.
- **hallucination_risk**:
  1. HIGH if any tool payload is missing its required key (per `_TOOL_REQUIRED_KEYS`).
  2. Else MEDIUM if a loop fired OR success_rate < 0.5.
  3. Else LOW.
- **success_rate** = successful `ToolInvocationLog` rows ÷ total logs.
- **task_completed** = last tool invocation returned `status: success`.

Baseline regression rule (canary):
- Regression fires if `efficiency_score < median(last 50 runs) * CANARY_EFFICIENCY_RATIO (0.8)`,
  OR an unexpected loop appeared, OR hallucination_risk jumped to HIGH.
- Alerts are suppressed until the baseline has ≥ `CANARY_MIN_SAMPLES` (10) runs.

---

## 11. Features index

### Evaluation
- Five personas with distinct behavioral profiles.
- Single, batch, and custom-prompt evaluation endpoints.
- **Real tool-calling agent loop** (plan → call → observe → repeat) behind a
  provider-agnostic `LLMProvider` abstraction. Groq default, HuggingFace
  fallback, both honest-to-the-metal with the same observability path.
- OpenAI-compatible JSON Schema definitions per tool.
- Transparent fallback to the random-tool simulator when a provider is
  unavailable, with the reason surfaced in the run result.
- Deterministic mock tools + a real HuggingFace tool (`facebook/bart-large-cnn`).
- Loop detection with configurable threshold.
- Payload-shape hallucination heuristic.

### Cost + token tracking
- Real token counts from provider responses when available; tiktoken
  fallback (with character-based last resort) when not.
- Per-model USD pricing table (Groq free-tier, OpenAI, Anthropic, HF).
  Unknown models fall back to a gpt-4o-mini rate so cost is never silently $0.
- Persisted per run alongside `agent_model` so cost history survives.
- Aggregated in `/api/v1/stats`: `total_cost_usd`, `avg_cost_per_run_usd`,
  `cost_by_persona`, `cost_by_model`.
- Dashboard cards for Total Cost and Total Tokens; sortable Cost column
  on the results table; cost delta on the compare modal.

### LLM-as-judge rubric scoring
- Second-pass grading of every agent run. `judge.judge_run` sends the
  user prompt + ordered tool sequence + final answer to any
  `LLMProvider` with a strict JSON schema prompt and parses back a
  rubric (overall + `task_completion`, `tool_efficiency`,
  `reasoning_quality`, `hallucination_avoidance`) with reasoning.
- Three-strategy JSON parser (pure, fenced, balanced-brace), scores
  clamped to `[0, 10]`, parse-failure envelope so a run is never lost.
- Judge cost tracked **separately** from agent cost on the `RunResult`
  (`judge_cost_usd`) so dashboards can split "work" from "grading."
- Persisted in six new DB columns with an idempotent `PRAGMA
  table_info` migration from the cost-era schema.
- `/api/v1/stats` returns `avg_judge_score`, `judge_coverage`,
  `judge_scored_runs`, `judge_total_cost_usd`,
  `judge_score_by_persona` — all averaged over `judge_parsed=1` rows
  only so failed parses don't drag the mean to zero.
- Prometheus: `judge_score` histogram labeled by persona + judge model
  (observed on parsed runs only); `judge_outcome_total` counter labeled
  by outcome so you can graph judge parse reliability over time.
- OTel: per-dimension span attributes
  (`shadoweval.judge_dim.hallucination_avoidance`, etc.) make Jaeger
  queries like "show runs where the judge flagged fabrication" trivial.
- UI: Avg Judge Score stat card, sortable Judge column with hover
  tooltip showing per-dimension breakdown + reasoning, judge delta on
  the compare modal.

### Dataset-driven model leaderboard
- End-to-end benchmarking path: `POST /api/v1/evaluate/dataset` →
  seeded sample selection → per-model provider build via `ModelSpec` →
  Agent + judge pipeline per (sample × model) → F1/EM grading →
  aggregation → ranked leaderboard. One endpoint produces the
  interview-facing screenshot.
- Hand-curated 15-sample HotpotQA-style benchmark lives at
  `backend/datasets_data/hotpot_sample.json` — small enough for CI,
  real enough for a benchmark. Multi-hop (`bridge`) + comparison
  samples with their own supporting paragraphs; schema is HotpotQA-
  compatible so the loader can later be pointed at the real dev set.
- `search_wiki(title)` tool scoped per-sample via a `ContextVar` —
  each benchmark sample installs its own paragraphs, the tool looks
  them up (case-insensitive + forgiving substring fallback), and the
  context is torn down in a `try/finally` so the next sample starts
  clean. Missing-context path returns a structured tool error so the
  model can self-correct instead of crashing the run.
- `llm_providers.get_provider(preferred, model=...)` gained a per-call
  model override so the same provider can be reused across models
  without mutating settings; `ModelSpec` wraps provider+model+display
  as a frozen dataclass so the leaderboard runner passes one opaque
  handle across async hops.
- Config: `LEADERBOARD_MODELS` (`"provider:model[:display]"` strings,
  three Groq free-tier models by default), `DATASET_MAX_SAMPLES`,
  `DATASET_CONCURRENCY`.
- Database: two new tables kept separate from `evaluations` because
  the shape differs (sample_id, ground_truth, F1/EM columns only make
  sense for a dataset run). `dataset_runs` (parent) + `dataset_results`
  (one per sample × model). Leaderboard aggregation ranks by
  `avg_f1 DESC, total_cost_usd ASC` so ties go to the cheaper model.
- `avg_judge_score` averages only `judge_parsed=1` rows and returns
  `NULL` (Python `None`) when no sample for that model had a parsed
  judge response — the UI reads that discriminant and renders "—"
  instead of a misleading 0.0.
- UI: `LeaderboardPanel` component below the results table with a
  benchmark+N selector, a Run-benchmark button (admin-protected), and
  a Past-runs dropdown to revisit any previous leaderboard pass
  without rerunning it.

### UI / UX
- React 19 + Vite dashboard with charts.
- Light/dark theme with persisted preference.
- Side-by-side comparison modal with numeric deltas, risk trend arrows, and a
  position-aware tool-sequence diff (added vs removed tools called out).
- Live event feed over WebSocket, 40-event ring buffer, auto-reconnect with
  exponential backoff.
- Canary status strip card above the dashboard.
- Admin-key modal with localStorage persistence.
- Toast notifications and error boundaries.

### Observability
- **Prometheus**: `agent_execution_latency_seconds` (Histogram),
  `api_error_total` (Counter), `estimated_usd_cost_total` (Counter,
  labels `provider`+`model`), `llm_tokens_total` (Counter, labels
  `provider`+`model`+`kind`), `run_cost_usd` (Histogram, labels
  `persona_name`+`provider`), `active_evaluations` (Gauge),
  `judge_score` (Histogram, labels `persona_name`+`judge_model`),
  `judge_outcome_total` (Counter, labels `judge_model`+`outcome`).
- **OpenTelemetry**: HTTP spans via `FastAPIInstrumentor`, custom spans
  `persona.<key>` and `tool.<name>`, enriched with `shadoweval.*` attributes
  (run_id, efficiency_score, hallucination_risk, latency_ms, task_completed).
  OTLP/HTTP export to Jaeger/Tempo/any collector; falls back to console.
- **Structured JSON logs** with request_id correlation.
- **Live WebSocket feed** fan-out broadcaster with bounded queues (slow
  consumers dropped rather than blocking producers).

### Canary & regression
- APScheduler `AsyncIOScheduler` on an interval.
- Rolling baseline (last 50 runs, median + p25).
- Slack/Discord-compatible webhook alerts with reason strings.
- Admin-triggered immediate run.

### Security
- Timing-safe admin-key comparison (`hmac.compare_digest` over SHA-256).
- Production guard refuses to boot with the placeholder admin key.
- Security headers middleware: `X-Content-Type-Options`, `X-Frame-Options`,
  `Referrer-Policy`, `Permissions-Policy`, `HSTS` in prod.
- Explicit CORS allowlist (origins, methods, headers, expose, max_age).
- Rate limits per endpoint via SlowAPI.
- `docs_url`/`redoc_url`/`openapi_url` disabled in production.
- `.env` and `.dockerignore` keep secrets out of the image.

### Containers & ops
- Multi-stage Dockerfiles for both services.
- Non-root users in both containers (`appuser` UID 1001 backend; nginx UID 101).
- Read-only root filesystem, `cap_drop: [ALL]`, `no-new-privileges`, scoped tmpfs.
- Healthchecks via Python stdlib (no curl inside runtime images).
- Nginx config with `server_tokens off`, immutable asset caching, `/ws/`
  passthrough with Upgrade/Connection headers.

### CI/CD
- `backend-test` — pytest suite (215 tests passing) with coverage upload.
- `frontend-typecheck` — `tsc --noEmit`.
- `backend-audit` — pip-audit hard-fail.
- `frontend-audit` — npm audit `--audit-level=high` hard-fail.
- `docker-smoke-test` — build both images, boot via compose, hit `/health`
  and verify the SPA serves `<!doctype html>`.
- `codeql` — security-and-quality queries across both languages, weekly re-scan.
- **PR evaluation gate** — runs persona evals against the deployed backend,
  computes the same regression rule, posts/updates a PR comment keyed by
  `<!-- shadoweval-pr -->`, hard-fails when `vars.SHADOWEVAL_FAIL_ON_REGRESSION`
  is `true`.

---

## 12. Technology choices and *why*

| Choice | Why this over alternatives |
|--------|---------------------------|
| **FastAPI** | Async-first, Pydantic-native, automatic OpenAPI, best-in-class WebSocket and middleware ergonomics. Flask lacks native async; Django is too heavy for a pure API. |
| **Pydantic v2 + pydantic-settings** | One source of truth for request/response schemas and env config, with validation at the boundary. Avoids hand-rolled marshmallow-style validators. |
| **SQLite (aiosqlite, WAL)** | Single-file, zero-ops, perfect for a demo + Railway free tier. WAL gives concurrent reader/writer safety. Postgres would be overkill for the data volume; migration is trivial if needed. |
| **APScheduler** | Pure-Python, no Redis/Celery dependency for a single-process scheduler. `AsyncIOScheduler` plays nicely with FastAPI's event loop. |
| **HuggingFace Inference (router.huggingface.co)** | Free, hosted, no infra; `router.huggingface.co` chosen after `api-inference.huggingface.co` failed DNS on Railway. `facebook/bart-large-cnn` chosen after flan-t5 returned "Model not supported by provider." |
| **Prometheus client** | De facto standard. Histograms are the right metric type for latency SLOs. |
| **OpenTelemetry** | Vendor-neutral tracing; one instrumentation covers Jaeger, Tempo, Honeycomb, Datadog, etc. |
| **SlowAPI** | Simple per-IP rate limiter that works on top of Starlette without needing Redis. |
| **python-json-logger** (with `SafeJsonFormatter`) | Structured logs that platforms like Railway/Datadog parse automatically. |
| **React 19 + Vite + TypeScript** | Fast HMR, modern type safety. Vite is the fastest dev loop. |
| **Recharts** | React-first chart primitives; easier to style than D3 directly. |
| **Framer Motion** | Minimal, declarative animation primitives for the stat-card entrance effect. |
| **Vanilla CSS with custom properties** | Theming via `--var` swapping is simpler than Tailwind's dark-mode classes for this app's scope. |
| **Docker Compose (not k8s)** | Project ships as a demo + Railway deploy; compose is the right fit. Images are already hardened enough to drop into k8s unchanged. |
| **GitHub Actions** | Free for public repos, zero config to pair with Codespaces + Railway + Vercel. |
| **CodeQL** | First-party SAST on both languages; no third-party token required. |

---

## 13. Deployment topology

**Live:**
- **Frontend** → https://agent-ops-shadow-eval.vercel.app/ (Vercel,
  auto-deploy on `main`). `VITE_API_BASE_URL` points at the Render backend.
- **Backend** → https://agentops-shadoweval.onrender.com (Render free
  tier; migrated from Railway after the trial expired). On Render:
  - `DB_PATH=/tmp/shadoweval.db` or a mounted persistent disk if provisioned.
  - `APP_ENV=production` disables `/docs`, enables HSTS, refuses the
    placeholder admin key on startup.
  - Env vars set in UI: `GROQ_API_KEY`, `HUGGINGFACE_API_KEY`,
    `HUGGINGFACE_MODEL`, `GROQ_MODEL`, `LEADERBOARD_MODELS`,
    `USE_REAL_AGENT=True`, `USE_JUDGE=True`, `USE_REAL_LLM`, `ADMIN_API_KEY`,
    `CORS_ORIGINS` (restricted to the Vercel origin), all `OTEL_*`
    and `CANARY_*`.
- **Prometheus / Jaeger** → run locally via compose for the demo.

**Verify deployed (reviewer-friendly):**
- `GET /health` → `{"status":"ok","db":"ok","environment":"production"}`
- `GET /metrics` → Prometheus text with real counter values
- Dashboard `/` → set admin key → run leaderboard → see F1 ranking live

---

## 14. Known limitations and what I would change next

These are honest constraints. If you're asked "what would you add?" use this list.

1. **No persistent disk on Render free tier.** SQLite resets per deploy. Fix:
   migrate to a managed Postgres (Supabase, Neon) with asyncpg; the aiosqlite
   layer is isolated behind `database.py` so the change is a one-day job.
2. **Persona behavior is synthetic.** A real system would seed personas from
   anonymized production transcripts. Fix: a corpus-replay persona that samples
   past user turns.
3. **Hallucination heuristic is shallow** — the original signal was a
   payload-shape check + success-rate proxy. Two stronger signals ship
   alongside it: the LLM-as-judge rubric scores
   `hallucination_avoidance` per run, and the dataset-driven leaderboard
   (`/evaluate/dataset`) now grades real answers against ground truth
   with F1 + exact-match, so fabrication shows up as a measurable F1
   drop rather than a heuristic flag. Fix next: wire the judge's
   `hallucination_avoidance < 5` runs AND leaderboard F1 regressions
   into the canary rule so a fabrication-prone model change trips an
   alert automatically.
4. **Single-tenant.** No user accounts; admin key is a single shared secret.
   Fix: OAuth (GitHub) + per-user API keys + row-level filters on the history
   table.
5. **Cost is tracked but not capped.** Real USD accounting ships — but
   there's no kill switch when a run budget is exceeded. Fix: a
   `monthly_budget_usd` setting that short-circuits the Agent provider
   and returns an advisory `cost_cap_exceeded` termination reason.
6. **Canary doesn't gate on cost regression yet.** Model-version
   changes now persist via `agent_model`, so a per-model baseline is
   straightforward; the regression rule just doesn't read it. Fix: add
   "cost per run doubled" as a regression trigger.
7. **WebSocket auth is open.** Anyone who can reach the host can subscribe.
   Fix: optional admin-key on the WS upgrade path.
8. **Frontend has no auth.** Admin-key modal is a convenience, not a real
   session. Fix: session cookies + CSRF.
9. **No distributed deployment.** Canary state is in-process; two replicas
    would fire redundant alerts. Fix: put the canary scheduler behind a lock
    (database row or Redis lease).
10. **Prompt-based tool parsing on HuggingFace can fail silently** if the
    model emits malformed JSON. Today we fall back to treating the output as
    plain text. A stricter fix is a retry with a corrective system prompt.

---

## 15. Questions you'll probably be asked — with answers

> **Looking for the plain-English version?** See
> [`INTERVIEW_PREP.md`](INTERVIEW_PREP.md) — same ground covered in simple
> language with a cheat-sheet of memorizable numbers at the end. This
> section below keeps the dense, technical answers for a deeper reviewer.

### "Why personas instead of a golden dataset?"
Golden datasets grade accuracy on a single distribution. Personas are a
distribution *per behavioral style*. A model can drop 20 % on adversarial
inputs while gaining 2 % overall — personas catch that.

### "Isn't this just structured logging?"
No. Logging is write-only. This is a closed loop: emit → persist → score →
baseline → alert → visualize. Also, trajectories here are typed and queryable
(`tool_sequence` is a JSON array indexed by persona), not free-form strings.

### "Why not LangSmith / Braintrust / Helicone?"
Those are great but they're trace *viewers*. ShadowEval is a trace *generator*
(the persona engine) plus a trace scorer plus a regression gate. You'd use
LangSmith for ad-hoc inspection; you'd use something like ShadowEval to
decide whether to ship a change.

### "SQLite in production?"
Yes, deliberately. Data volume is low (one row per run), reads are append-only,
WAL mode handles concurrent readers safely. If this were multi-tenant or
multi-region I'd move to Postgres — the DAL is already isolated.

### "What stops you from losing WebSocket events on reconnect?"
Today, nothing — the broadcaster is fire-and-forget. If you reconnect you
start from the next event. This is acceptable because the DB is the system of
record; the WS is for live UX, not replay. A replay buffer would be a one-day
add if we need "catch up from last event id."

### "How do you know the metrics are right?"
Three defenses. (1) `pytest` covers the validator's edge cases: zero tools,
missing keys, loops, low success rate. (2) The OTel span tree is a visual
cross-check — in Jaeger you can confirm the number of `tool.*` spans matches
`total_tool_calls`. (3) The live feed shows the same events in real time.

### "What was the hardest bug you fixed?"
`tracked_tool_call` was originally decorated as `@asynccontextmanager`, but
callers awaited it as a plain coroutine. Python silently discards the async
generator in that case — so `tracker.record` never ran, every evaluation showed
`total_tool_calls=0`, and latencies were sub-millisecond. The fix was to drop
the decorator and make it a regular `async def`. This is a good story because
it shows (a) you can read language semantics, (b) you spotted an impossible
latency number, (c) you fixed it root-cause.

### "Why bart-large-cnn? It's a summarizer."
Two reasons. First, HF's `hf-inference` provider confirmed support for it, and
the earlier choice (`google/flan-t5-base`) was returning HTTP 400. Second, the
tool wraps the response as-is, so a summarizer works just as well for a demo
that asks for short analytical responses. Trivially swappable via
`HUGGINGFACE_MODEL`.

### "Rate limits — why those numbers?"
`/evaluate` → 10/min (one developer poking around).
`/evaluate/batch` → 2/min (batch is ~5× more expensive).
`/evaluate/custom` → 5/min (hits real LLM, so bounded cost per minute).
These are per-IP and tuned for a demo; a real deployment would use per-API-key
limits.

### "How does the PR gate decide 'regression'?"
Identical rule to the in-app canary: if `efficiency < 0.8 × median(last 50
runs)`, or a loop appeared where none should, or risk jumped to HIGH. Posted
as a markdown table in a PR comment keyed by an HTML marker so re-runs *update*
instead of appending.

### "Security?"
Timing-safe admin-key comparison, security headers middleware, HSTS in prod,
explicit CORS allowlist, rate limits, docs disabled in prod, non-root
containers with read-only rootfs, pip-audit + npm audit + CodeQL in CI,
`.dockerignore` to keep `.env` and test DBs out of images.

### "If I give you two weeks, what do you add?"
In order: (1) point the benchmark loader at the real HotpotQA dev set
behind the same schema, (2) cost ceiling that halts calls when
`estimated_usd_cost_total` crosses a monthly budget, (3) Postgres
migration behind the same DAL, (4) semantic hallucination check with
an NLI model layered on top of the existing F1 signal, (5) wire the
judge's `hallucination_avoidance` and leaderboard F1 regressions into
the canary rule, (6) per-user API keys.

### "What's in the brief in one sentence if I only had 30 seconds?"
"It's an evaluation harness that drives five synthetic user personas AND
a dataset-driven multi-hop QA benchmark against a real tool-calling LLM
agent (Groq native tools by default, HuggingFace prompt-based as
fallback, swappable by one env var), ranks models on a leaderboard with
F1 + exact-match + LLM-as-judge rubric scores, tracks real tokens and
USD cost per model with tiktoken + a per-model pricing table, streams
live events to a dashboard, persists history in WAL-mode SQLite with
backward-compatible migrations, exports OpenTelemetry spans and
Prometheus metrics (labeled by provider + model + judge model), and
runs a scheduled canary with regression alerts and a GitHub PR gate —
containerized, scanned, and deployed to Vercel + Render."

### "Why did you build the provider abstraction yourself instead of using LangChain?"
Three reasons. First, the contract I need is small —
`chat(messages, tools) → ChatResponse` — and the LangChain surface is a
much larger bet than this project requires. Second, LangChain's tool-calling
layer wraps and unwraps responses in ways that make it harder to attribute
tokens and preserve provider-specific telemetry, which matters for the
cost/observability story. Third, writing the layer myself keeps the code
readable to a reviewer in one pass and makes the keyword "provider-agnostic
LLM abstraction" literally true on my resume rather than a wrapper around
someone else's abstraction.

---

## 16. What you can personally change before the presentation

Low-effort, high-signal edits you can make tonight:

- **Set `OTEL_ENABLED=True` and point `OTEL_EXPORTER_OTLP_ENDPOINT` at a local
  Jaeger (docker one-liner in the README).** Being able to open Jaeger during
  the demo and point at a `persona.power_user` span tree is instantly convincing.
- **Pre-seed 20–30 history rows** by running `/evaluate/batch` a few times
  before the demo, so the charts aren't empty.
- **Enable the canary** (`CANARY_ENABLED=True`, interval 5 min) and configure a
  Discord webhook so you can show a live regression alert if one fires.
- **Open the `/metrics` endpoint** in a tab before the demo so you can show the
  raw histogram buckets.
- **Record a 30-second clip of the Compare modal** showing a real regression
  between two runs; drop it into the README.
- **Add a "known limitations" blurb to the README's bottom** — interviewers
  love honesty about scope.

---

## 17. File tree (annotated)

```
agentops-shadoweval/
├── backend/
│   ├── api.py                # FastAPI app + routes + middleware + WS
│   ├── agent.py              # Real tool-calling Agent loop
│   ├── canary.py             # Scheduled canary + regression alerts
│   ├── config.py             # pydantic-settings singleton
│   ├── database.py           # aiosqlite WAL DAL
│   ├── events.py             # EventBroadcaster for live feed
│   ├── llm_providers.py      # Groq + HuggingFace provider abstraction
│   ├── logging_config.py     # SafeJsonFormatter + RequestIDMiddleware
│   ├── personas.py           # Five PersonaProfile dicts
│   ├── token_metering.py     # tiktoken counts + per-model USD pricing
│   ├── judge.py              # LLM-as-judge rubric scorer
│   ├── benchmarks.py         # HotpotQA-style loader + F1/EM grading
│   ├── datasets_data/        # Hand-curated benchmark JSONs
│   ├── tool_schemas.py       # OpenAI-compatible tool JSON schemas
│   ├── tools.py              # TOOL_REGISTRY (DB, calc, HF LLM, wiki)
│   ├── tracker.py            # TrajectoryTracker + tracked_tool_call
│   ├── tracing.py            # OpenTelemetry bootstrap
│   ├── traffic_engine.py     # run_persona + run_dataset_benchmark + dispatch
│   ├── validator.py          # EvaluationReport scoring
│   ├── requirements.txt      # pinned deps (fastapi 0.165 etc.)
│   ├── requirements-dev.txt  # dev/test deps
│   ├── Dockerfile            # Multi-stage, non-root, slim-python
│   ├── .dockerignore
│   ├── .env.example
│   └── tests/                # 215 tests across every module incl. judge, benchmarks, dataset-runner, leaderboard
├── frontend/
│   ├── src/                  # React components, hooks, utils, types
│   ├── Dockerfile            # nginx-unprivileged
│   ├── nginx.conf            # Security headers + WS passthrough
│   └── vite.config.ts
├── scripts/
│   └── pr_eval.py            # Stdlib-only PR-gate CLI
├── .github/workflows/
│   ├── ci.yml                # test + typecheck + audit + docker-smoke
│   ├── codeql.yml            # SAST, Python + JS/TS, weekly
│   └── shadoweval-pr.yml     # PR eval gate (comments + hard-fail)
├── docker-compose.yml        # read_only, cap_drop ALL, no-new-privileges
├── prometheus.yml
├── Makefile
├── README.md
├── PROJECT_BRIEF.md          # (this file)
└── LICENSE
```

---

## 18. Environment variables cheat sheet

Production-essential:
```
APP_ENV=production
LOG_LEVEL=INFO
CONCURRENCY_LIMIT=3
LOOP_THRESHOLD=4
PROMETHEUS_ENABLED=True
USE_REAL_LLM=True
HUGGINGFACE_API_KEY=<new rotated token>
HUGGINGFACE_MODEL=facebook/bart-large-cnn
ADMIN_API_KEY=<new long random>
CORS_ORIGINS=["https://agent-ops-shadow-eval.vercel.app"]
DB_PATH=/tmp/shadoweval.db           # Render free tier
```

Real agent mode:
```
USE_REAL_AGENT=True
LLM_PROVIDER=groq                    # or "huggingface"
GROQ_API_KEY=<free at console.groq.com>
GROQ_MODEL=llama-3.3-70b-versatile
HUGGINGFACE_AGENT_MODEL=mistralai/Mistral-7B-Instruct-v0.3
AGENT_MAX_ITERATIONS=6
AGENT_HTTP_TIMEOUT_SECONDS=20
```

Observability:
```
OTEL_ENABLED=True
OTEL_SERVICE_NAME=shadoweval-backend
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
OTEL_CONSOLE_EXPORT=False
```

Canary:
```
CANARY_ENABLED=True
CANARY_INTERVAL_MINUTES=60
CANARY_PERSONAS=["power_user","skeptical_auditor"]
CANARY_WEBHOOK_URL=<slack/discord>
CANARY_BASELINE_WINDOW=50
CANARY_EFFICIENCY_RATIO=0.8
CANARY_MIN_SAMPLES=10
```

---

**You now have everything.** Read this once end-to-end, then re-read sections 2,
3, 5, 10, and 15 on the morning of the presentation.
