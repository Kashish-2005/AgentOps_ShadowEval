# AgentOps-ShadowEval — Project Reference

> Internal technical reference. Everything you need to understand how this project
> works, module by module, and the bug surface I inherited when I started cleaning
> it up. Kept here so that future-me (and any reviewer) can pick up the thread
> without re-deriving it from the source.

---

## 1. One-line pitch

A production-oriented LLM agent evaluation framework: simulate persona-based
interactions against a small tool fleet, track the whole tool trajectory,
detect infinite loops, score hallucination risk, persist results, and expose
a React dashboard + Prometheus metrics for ops-style observability.

---

## 2. What the project actually does

The core loop is:

1. Pick a persona (or supply a custom prompt).
2. The traffic engine simulates that persona's behavior — it issues 2–5 random
   tool calls across a small registry (`query_database`, `financial_calculator`,
   `query_llm`). Adversarial testers randomly send malformed payloads.
3. Every tool call is executed inside `tracked_tool_call`, which records the
   invocation in a `TrajectoryTracker`. The tracker counts per-tool calls; if
   one exceeds `LOOP_THRESHOLD` it raises `InfiniteLoopError` → the run is
   flagged as `loop_detected`.
4. After all calls complete (or the loop trips), `validator.evaluate` produces
   an `EvaluationReport`: task completion, efficiency score, hallucination risk,
   success rate, notes.
5. The API wraps this in a `RunResult`, inserts it into SQLite, updates Prometheus
   counters, and returns it to the frontend.
6. The dashboard renders stat cards, a live feed, three Recharts visualizations,
   and a sortable history table.

A "custom prompt" mode forces a single real HuggingFace LLM call
(`facebook/bart-large-cnn` via `router.huggingface.co/hf-inference`) with the
user's exact text.

---

## 3. Tech stack

| Layer | Stack |
|-------|-------|
| Backend | Python 3.11, FastAPI, Pydantic v2, pydantic-settings, aiosqlite, aiohttp, slowapi (rate-limiting), prometheus-client, python-json-logger |
| Frontend | React 19, TypeScript, Vite, Recharts, Framer Motion (vanilla CSS, no Tailwind) |
| Infra | Docker, Docker Compose, GitHub Actions CI, Prometheus |
| Hosting | Railway (backend, with `/data` volume), Vercel (frontend) |

---

## 4. Architecture

```
Personas ─┐
          ├─► Traffic Engine ─► tracked_tool_call ─► Tracker
Tools ────┘                                            │
  • query_database  (mock)                             ▼
  • financial_calc  (mock)                          Validator ─► EvaluationReport
  • query_llm       (HF Inference / mock)              │
                                                       ▼
                                                  FastAPI Layer
                                                   │     │     │
                                                   ▼     ▼     ▼
                                                SQLite  Prom.  React UI
```

Rate limits per endpoint:
- `/api/v1/evaluate` → 10/min
- `/api/v1/evaluate/batch` → 2/min
- `/api/v1/evaluate/custom` → 5/min

CORS, request-id middleware, JSON logging in production, plain logging in dev.

---

## 5. Module-by-module

### 5.1 `backend/config.py`
Pydantic Settings singleton. Reads `.env`. Exposes `APP_ENV`, `LOG_LEVEL`,
`DB_PATH`, `LOOP_THRESHOLD`, `CONCURRENCY_LIMIT`, `CORS_ORIGINS`,
`USE_REAL_LLM`, `HUGGINGFACE_API_KEY`, `HUGGINGFACE_MODEL`,
`ADMIN_API_KEY`, `ESTIMATED_COST_PER_TOKEN_USD`.
`is_production` is derived from `APP_ENV == "production"`.

### 5.2 `backend/logging_config.py`
- `request_id_var` — `ContextVar` set by `RequestIDMiddleware` per-request.
- `RequestIDFilter` — injects `request_id` onto every log record.
- `SafeJsonFormatter` — subclass that pulls `levelname` straight off the
  `LogRecord` to avoid the `pythonjsonlogger` `rename_fields` KeyError bug.
- `setup_logging(level, json_format)` — clears existing handlers, mounts stdout
  handler, chooses JSON or human formatter.

### 5.3 `backend/personas.py`
Static dict of 5 `PersonaProfile` TypedDicts: `skeptical_auditor`,
`frustrated_consumer`, `power_user`, `naive_first_timer`, `adversarial_tester`.
Each has `name`, `behavior`, `query_style`, `expected_tool_calls`,
`risk_tolerance`.
`get_persona(name)` and `list_personas()` are the public API.

### 5.4 `backend/tools.py`
Three async tools returning `ToolResult`:
- `query_database(payload)` — mock lookups into a hardcoded `users`/`orders`
  dict. 30ms sleep.
- `financial_calculator(payload)` — `sum` / `avg` / `compound_interest`.
- `query_llm_inference(payload)` — hits HuggingFace router if
  `USE_REAL_LLM=true`, else returns a deterministic mock string.

A `TOOL_REGISTRY` dict maps names → callables.

### 5.5 `backend/tracker.py`
`TrajectoryTracker` holds a list of `ToolInvocationLog`s and a dict of per-tool
call counts. `record(log)` increments the counter and raises
`InfiniteLoopError` once a tool exceeds `loop_threshold`.
`tracked_tool_call(tracker, fn, payload)` is the usage helper: it runs the
tool, builds a log from the result, and records it. The historical bug here
was that this used to be an `@asynccontextmanager`, which made every `await`
call silently discard the generator — tool sequences recorded names but zero
runtime, and `tracker.record` was never actually reached.

### 5.6 `backend/validator.py`
`evaluate(tracker, persona_name, latency_ms, loop_detected)` produces an
`EvaluationReport`:
- `task_completed` — last log's `response_status == "success"`.
- `efficiency_score` — `max(1, 10 - total_calls)`.
- `hallucination_risk` — `HIGH` if any logged payload is structurally
  malformed, else `LOW`.
- `success_rate` — ratio of success logs.
- `notes[]` — human-readable commentary.
- `risk_factors[]` — machine-readable list.

### 5.7 `backend/traffic_engine.py`
`RunResult` Pydantic model is the wire shape.
`run_persona(persona, semaphore, custom_prompt=None)` is the simulator:
- with `custom_prompt`, single forced call to `query_llm`;
- otherwise, N random tool calls (N in [2..5]) with adversarial tester
  occasionally sending malformed payloads;
- builds a token-count heuristic from `query_style`;
- returns a `RunResult` with the embedded `EvaluationReport`.
`run_all_personas(personas, concurrency_limit)` fans out `run_persona` with an
`asyncio.Semaphore`.

### 5.8 `backend/database.py`
Async SQLite via `aiosqlite`.
- `get_db()` — context manager that opens a fresh connection with
  `journal_mode=WAL` and `busy_timeout=5000`.
- `init_db()` — `CREATE TABLE IF NOT EXISTS evaluations (...)`.
- `insert_evaluation(record)` — writes one row, serializing list fields to
  JSON.
- `get_all_evaluations(limit)` / `get_evaluations_by_persona(persona, limit)`
  / `delete_evaluation(id)` — straightforward CRUD.
- `get_stats()` — aggregate numbers for the dashboard: total runs, avg
  efficiency, avg latency, loop rate, risk distribution, runs by persona.

`EvaluationRecord` Pydantic model is the row shape.

### 5.9 `backend/api.py`
FastAPI app. Endpoints:
- `GET /health` — uptime/version.
- `GET /api/v1/personas` — persona list.
- `POST /api/v1/evaluate` — single run (rate-limited 10/min).
- `POST /api/v1/evaluate/batch` — concurrent multi-persona run (2/min).
- `POST /api/v1/evaluate/custom` — real user prompt via LLM (5/min).
- `GET /api/v1/history` — recent records, optional `?persona=`.
- `GET /api/v1/stats` — aggregate numbers.
- `DELETE /api/v1/history/{id}` — admin-only (`X-Admin-Key` header).
- `GET /metrics` — Prometheus scrape.

Prometheus metrics: `agent_execution_latency_seconds`,
`api_error_total`, `estimated_usd_cost_total`, `active_evaluations`.

### 5.10 Frontend

- `App.tsx` — top-level state: `results` (live runs), `history` (from DB),
  `personas`, `stats`, `loading`, `backendOnline`. Boots by calling the API
  three times in parallel.
- `Header.tsx` — brand, version pill, backend status dot, run count.
- `StatCard.tsx` — one of the four KPI cards up top.
- `PersonaForm.tsx` — two-tab configurator (simulate / custom prompt).
- `LiveFeed.tsx` — 5 most recent live runs, with risk-coloured left border.
- `MetricsChart.tsx` — three Recharts panels: avg latency, avg efficiency,
  time-series latency with mean reference line, and a persona radar.
- `ResultsTable.tsx` — sortable table, per-row delete, tool-sequence chips.
- `Toast.tsx` + `useToast.ts` — the toast system.
- `ErrorBoundary.tsx` — classic class-component error boundary wrapping the
  chart and table.
- `utils/api.ts` — thin fetch wrapper, `ApiError` for non-2xx responses.
- `utils/format.ts` — latency/score/timestamp/risk-colour helpers.

---

## 6. Data shapes on the wire

```ts
RunResult {
  run_id: string
  persona_name: string            // persona key (e.g. "power_user")
  persona_display_name: string    // human label (e.g. "Power User")
  latency_ms: number
  simulated_token_count: number
  loop_detected: boolean
  tool_sequence: string[]
  evaluation: {
    task_completed: boolean
    efficiency_score: number
    loop_detected: boolean
    hallucination_risk: "low" | "medium" | "high"
    total_tool_calls: number
    success_rate: number
    persona_name: string
    latency_ms: number
    notes: string[]
    risk_factors: string[]
  }
}

EvaluationRecord {
  id: number
  persona: string
  persona_display_name: string
  latency_ms: number
  tokens: number
  efficiency_score: number
  loop_detected: boolean
  hallucination_risk: "low" | "medium" | "high"
  task_completed: boolean
  success_rate: number
  tool_sequence: string[]
  notes: string[]
  risk_factors: string[]
  timestamp: string
}

DashboardStats {
  total_runs: number
  avg_efficiency: number
  avg_latency_ms: number
  loop_detection_rate: number
  risk_distribution: { low: number; medium: number; high: number }
  runs_by_persona: Record<string, number>
}
```

---

## 7. Environment variables

| Name | Where | Default | Notes |
|------|-------|---------|-------|
| `APP_ENV` | backend | development | development / staging / production |
| `LOG_LEVEL` | backend | INFO | — |
| `DB_PATH` | backend | ./shadoweval.db | Railway mounts `/data` |
| `LOOP_THRESHOLD` | backend | 4 | Max same-tool calls before loop error |
| `CONCURRENCY_LIMIT` | backend | 3 | Default semaphore size |
| `CORS_ORIGINS` | backend | `["http://localhost:5173"]` | Frontend dev URL |
| `USE_REAL_LLM` | backend | false | Toggle HF inference |
| `HUGGINGFACE_API_KEY` | backend | — | Required if `USE_REAL_LLM=true` |
| `HUGGINGFACE_MODEL` | backend | facebook/bart-large-cnn | — |
| `ADMIN_API_KEY` | backend | change-this-in-production | Required for DELETE |
| `VITE_API_BASE_URL` | frontend | http://localhost:8000 | Backend origin |

> `VITE_ADMIN_API_KEY` **was** used by the frontend. It is removed: Vite bakes
> env vars into the client bundle, so an admin key exposed that way is just a
> public key. The delete flow now proxies through the API with an admin
> session header entered by the operator directly.

---

## 8. Bug surface I found on first pass

Grouped by severity. All are fixed on the cleanup branch; see commits for the
actual diffs.

### Critical

1. **Admin key leaked to the frontend bundle.** `api.ts` read
   `import.meta.env.VITE_ADMIN_API_KEY` and sent it on every DELETE request.
   Any user viewing the compiled JS could lift the key and wipe records.
2. **`hallucination_risk` vs `risk` field-name mismatch.** The backend
   `EvaluationRecord` persists a column named `risk`; the frontend's
   `EvaluationRecord` type and every reader expected `hallucination_risk`.
   Every history row showed `undefined` as its risk badge, and risk-colour
   logic silently fell through to `low`. Fixed by renaming the backend field
   to `hallucination_risk` end-to-end.
3. **`persona_name` populated with the display name, not the key.**
   `run_persona` set `persona_name=persona["name"]`, which is the *display*
   name (`"Skeptical Auditor"`). The `?persona=` filter on
   `/api/v1/history` therefore never matched, and `runs_by_persona` in stats
   showed display names as keys. Fixed by passing the persona key through.
4. **`RunResult.run_id` missing from backend response.** Frontend used
   `run_id` as the React key in `LiveFeed` and `ResultsTable`. With `undefined`
   keys React's reconciler got confused and animations stuttered on every
   batch run.

### Important

5. **`HallucinationRisk` enum had no `MEDIUM`** despite the API, DB, and
   dashboard treating risk as low/medium/high. The validator could physically
   never produce medium, and the stats query always returned 0 for it.
6. **`App.tsx` `useEffect` missing `showToast` dep.** React Hooks lint
   warning; also a real stale-closure risk if the toast implementation ever
   captures state.
7. **`tools.py` read env directly.** `os.getenv("USE_REAL_LLM")` etc.
   bypasses pydantic-settings and makes tests harder to isolate.
8. **`traffic_engine.py` called `logging.basicConfig` at import time.** That
   races with `setup_logging` in the API lifespan — whichever runs first wins.
9. **DB directory not auto-created.** If `DB_PATH=/data/shadoweval.db` and
   `/data` doesn't exist (local dev outside Docker), `init_db` fails on
   startup.
10. **Validator didn't check `query_llm` payloads.** Only `query_database`
    and `financial_calculator` were inspected, so malformed LLM calls never
    raised risk.
11. **`.env.example` out of date.** Missing `USE_REAL_LLM`, `HUGGINGFACE_*`,
    `ADMIN_API_KEY`. Copying it as-is produced an app that silently refused
    deletes.
12. **`/health` didn't exercise the DB.** Healthcheck lied when the DB
    volume wasn't mounted.

### Minor / housekeeping

13. `App.css` was a leftover from the Vite starter template and not imported
    anywhere.
14. Default `ADMIN_API_KEY` of `"change-this-in-production"` is a footgun —
    dropped it from the default and made the var required when the DELETE
    endpoint is hit.

---

## 9. UI changes

- Rewrote the colour tokens to include a consistent accent set and hover
  states; the old scheme had three different "cyan" shades that drifted
  across components.
- Added a theme toggle (light / dark) in the header. Light mode uses a
  near-paper background and keeps the cyan accent for continuity.
- Collapsed the duplicated metadata lines on the stat cards and added a
  subtle trend arrow slot (populated once we have two consecutive stats
  snapshots).
- Swapped the brand lockup for a small logo mark + wordmark so the header
  reads cleanly on narrow viewports.
- Added a footer with a link to the GitHub repo and the current build
  commit (pulled from `VITE_COMMIT_SHA` when present).
- Tightened spacing on the results table and gave the risk badge a stronger
  shape so it's legible at a glance.
- Removed the confetti-prone `scanline` animation that only ran once and
  left dead CSS behind.

See the commit history for each UI diff in isolation.

---

## 10. Where to run things

```bash
# Backend
cd backend
python -m venv venv
venv/Scripts/activate            # Windows
pip install -r requirements-dev.txt
uvicorn api:app --reload

# Frontend
cd frontend
npm install
npm run dev

# Everything
docker compose up --build
```

Tests: `cd backend && pytest tests/ -v`.
Frontend typecheck: `cd frontend && npx tsc --noEmit`.
