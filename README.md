# AgentOps-ShadowEval

Production LLM agent evaluation framework. Simulates persona-based interactions,
tracks tool trajectories, detects infinite loops, scores hallucination risk,
and validates real LLM responses via HuggingFace inference.

[![CI](https://github.com/Kashish-2005/AgentOps_ShadowEval/actions/workflows/ci.yml/badge.svg)](https://github.com/Kashish-2005/AgentOps_ShadowEval/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Docker](https://img.shields.io/badge/docker-ready-blue)

---

## Live Demo

- **Dashboard:** https://agent-ops-shadow-eval.vercel.app/
- **Backend API:** https://agentops-shadoweval.onrender.com
- **API Docs:** https://agentops-shadoweval.onrender.com/docs
- **Health check:** https://agentops-shadoweval.onrender.com/health
- **Prometheus metrics:** https://agentops-shadoweval.onrender.com/metrics

> **Reviewers:** open the dashboard, scroll to the **Model Leaderboard** panel,
> and you'll see live F1 / exact-match / cost / judge-score comparisons across
> three Groq models on a multi-hop QA benchmark. See
> [INTERVIEW_PREP.md](INTERVIEW_PREP.md) for a plain-English feature tour and
> interview-ready Q&A.

---

## What is AgentOps-ShadowEval?

AgentOps-ShadowEval is a production-oriented evaluation framework for
LLM-powered agents. Instead of only measuring final answers, it evaluates
how an agent reaches those answers — tracking tool usage, execution flow,
latency, hallucination risk, and behavioral efficiency across a complete
agent trajectory.

The framework drives five distinct user personas against a real
tool-calling LLM agent that plans, calls tools, observes results, and
iterates until it reaches a final answer — through a provider-agnostic
abstraction over Groq (native tool calling) and HuggingFace (prompt-based
fallback). Every tool invocation is captured by a trajectory tracker,
scored for efficiency and hallucination risk, and persisted in SQLite with
WAL mode for concurrent write safety. Prometheus metrics, OpenTelemetry
spans, structured JSON logs, and a WebSocket live-event feed are emitted
for every run and correlated by a single `run_id`. A React dashboard
visualizes the data in real time; users can submit their own prompts
through the custom evaluation endpoint.

---

## Architecture

```mermaid
graph TD
    A[Personas] --> B[Traffic Engine]
    B -->|USE_REAL_AGENT=True| AG[Agent loop]
    B -->|USE_REAL_AGENT=False| RT[Random tool selector]

    AG --> LP[LLM Provider]
    LP --> GQ[Groq native tool calling]
    LP --> HF[HuggingFace prompt-based]

    subgraph Tools
        T1[query_database mock]
        T2[financial_calculator mock]
        T3[query_llm HuggingFace]
    end

    AG --> T1
    AG --> T2
    AG --> T3
    RT --> T1
    RT --> T2
    RT --> T3

    T1 --> C[Trajectory Tracker]
    T2 --> C
    T3 --> C

    C --> D[Validator]
    D --> E[FastAPI Backend]

    E --> F[(SQLite WAL)]
    E --> G[Prometheus]
    E --> OT[OpenTelemetry]
    E --> WS[WebSocket live feed]
    E --> H[React Dashboard]

    H -->|Custom Prompt| E
```

---

## Tech Stack

**Backend:** Python 3.11, FastAPI, Pydantic v2, aiosqlite (WAL), aiohttp,
prometheus-client, python-json-logger, slowapi, APScheduler, OpenTelemetry
(API/SDK/OTLP + FastAPI instrumentation), tiktoken for real token counting
and per-model USD cost estimation.

**Agent runtime:** Groq Cloud (`llama-3.3-70b-versatile`, native OpenAI-
compatible tool calling) with HuggingFace Inference as a prompt-based
fallback — behind one `LLMProvider` interface.

**Frontend:** React 19, TypeScript, Vite, Recharts, Framer Motion, vanilla
CSS with custom properties.

**Infrastructure:** Docker (multi-stage, non-root, read-only rootfs),
Docker Compose, GitHub Actions CI (pytest + typecheck + pip-audit +
npm audit + CodeQL + docker smoke test + PR evaluation gate), Prometheus,
Vercel (frontend), Render (backend).

---

## Quick Start

```bash
git clone https://github.com/Kashish-2005/AgentOps_ShadowEval.git
cd AgentOps_ShadowEval

cp backend/.env.example backend/.env
# Add your HUGGINGFACE_API_KEY to backend/.env

docker compose up --build
# Frontend:   http://localhost:80
# Backend:    http://localhost:8000
# Prometheus: http://localhost:9090
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Health check with version and environment |
| GET | /api/v1/personas | List all 5 registered personas |
| POST | /api/v1/evaluate | Run single persona simulation |
| POST | /api/v1/evaluate/batch | Run all personas concurrently |
| POST | /api/v1/evaluate/custom | Evaluate a real user-submitted prompt via LLM |
| GET | /api/v1/history | Fetch evaluation history with optional persona filter |
| GET | /api/v1/stats | Aggregate dashboard statistics |
| DELETE | /api/v1/history/{id} | Delete a single evaluation record |
| GET | /metrics | Prometheus metrics scrape endpoint |

---

## Personas

| Key | Display Name | Behavior | Expected Tool Calls |
|-----|-------------|----------|-------------------|
| skeptical_auditor | Skeptical Auditor | Verifies every claim, demands logical proof | 4 |
| frustrated_consumer | Frustrated Consumer | Short, impatient, urgent requests | 1 |
| power_user | Power User | Complex multi-step technical workflows | 6 |
| naive_first_timer | Naive First-Timer | Verbose, provides too much irrelevant context | 1 |
| adversarial_tester | Adversarial Tester | Deliberately probes edge cases and malformed inputs | 3 |

---

## Prometheus Metrics

| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `agent_execution_latency_seconds` | Histogram | `persona_name` | End-to-end latency per persona run |
| `api_error_total` | Counter | `error_type`, `endpoint` | Total API errors |
| `estimated_usd_cost_total` | Counter | `provider`, `model` | Cumulative USD spent, split by provider + model |
| `llm_tokens_total` | Counter | `provider`, `model`, `kind` | Cumulative tokens, split by prompt vs completion |
| `run_cost_usd` | Histogram | `persona_name`, `provider` | Per-run USD cost distribution |
| `active_evaluations` | Gauge | — | Number of evaluations currently in progress |
| `judge_score` | Histogram | `persona_name`, `judge_model` | LLM-as-judge overall rubric score (1-10), observed only when the judge parsed |
| `judge_outcome_total` | Counter | `judge_model`, `outcome` | Judge invocation outcomes (`parsed` vs `unparseable`) — divide to get parse reliability |

Random-mode runs report as `provider="simulator"`, `model="none"` so
Grafana can split spend by real provider vs simulator at a glance.

---

## Engineering Highlights

**Critical async bug fix:** `tracked_tool_call` was implemented as an
`@asynccontextmanager` generator but called throughout the codebase as a
plain `await`-ed coroutine. Python silently creates and discards async
generators when awaited instead of entering them with `async with`, meaning
every tool call appeared to succeed (the tool name was appended to
`tool_sequence`) but `tracker.record()` was never actually called. The result
was evaluations showing `total_tool_calls: 0` with `latency_ms` under 1ms
despite supposedly executing multiple tools. Fixed by removing the context
manager decorator and converting to a plain async function that returns the
result directly.

**Production DNS debugging on Railway:** HuggingFace requests failed with
`getaddrinfo failed` on `api-inference.huggingface.co`. Isolated this as a
Railway-specific DNS resolution failure by confirming the same code worked
against other hostnames. Fixed by switching to the HuggingFace router
endpoint (`router.huggingface.co`) which resolves correctly from Railway's
container network.

**Model compatibility resolution:** The router endpoint returned HTTP 400
`Model not supported by provider hf-inference` for `google/flan-t5-base`.
Systematically tested alternative models and standardized on
`facebook/bart-large-cnn` which is confirmed supported by the hf-inference
provider on the router endpoint.

**Production JSON logging crash:** `pythonjsonlogger`'s `rename_fields`
parameter raised `KeyError: 'levelname'` on every log statement in production,
flooding Railway deploy logs with tracebacks while actual log content was
lost. Fixed by implementing a custom `SafeJsonFormatter` subclass that reads
`levelname` directly from the `LogRecord` object attribute (always present)
rather than relying on it being pre-populated in the formatted dict.

---

## Running Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest tests/ -v
# 215 tests across tools, tracker, validator, canary, security, tracing,
# LLM providers (including per-run model override + ModelSpec), agent
# loop, traffic-engine agent integration, token metering (tiktoken +
# pricing), LLM-as-judge rubric + instrumentation, the DB cost + judge
# column migrations, dataset-driven benchmarking (HotpotQA loader, F1/EM
# grading, leaderboard aggregation, dataset-run lifecycle)
```

---
## Project Structure

```text
AgentOps-ShadowEval/
├── backend/
│   ├── api.py                    # FastAPI routes + middleware + WebSocket
│   ├── agent.py                  # Tool-calling Agent loop
│   ├── canary.py                 # Scheduled canary + regression detection
│   ├── config.py                 # pydantic-settings singleton
│   ├── database.py               # aiosqlite WAL DAL
│   ├── events.py                 # EventBroadcaster for live feed
│   ├── llm_providers.py          # Groq + HuggingFace provider abstraction
│   ├── logging_config.py         # Structured JSON logging + request_id
│   ├── personas.py               # Five PersonaProfile definitions
│   ├── token_metering.py         # tiktoken counts + per-model USD pricing
│   ├── judge.py                  # LLM-as-judge rubric scorer
│   ├── benchmarks.py             # HotpotQA-style loader + EM/F1 grading
│   ├── datasets_data/            # Curated benchmark JSONs
│   ├── tool_schemas.py           # OpenAI-compatible tool JSON schemas
│   ├── tools.py                  # TOOL_REGISTRY (DB, calc, HF LLM, wiki)
│   ├── tracing.py                # OpenTelemetry bootstrap
│   ├── tracker.py                # TrajectoryTracker + loop detection
│   ├── traffic_engine.py         # run_persona + benchmark runner
│   ├── validator.py              # EvaluationReport scoring
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── pyproject.toml
│   ├── .env.example
│   ├── Dockerfile                # Multi-stage, non-root, slim-python
│   └── tests/                    # 215 tests (pytest + pytest-asyncio)
│
├── frontend/
│   ├── src/                      # React 19 + Vite + TypeScript
│   ├── package.json
│   ├── Dockerfile                # nginx-unprivileged
│   ├── nginx.conf                # security headers + WS passthrough
│   └── vite.config.ts
│
├── scripts/
│   └── pr_eval.py                # Stdlib-only PR-gate CLI
├── .github/workflows/
│   ├── ci.yml                    # test + typecheck + audit + docker-smoke
│   ├── codeql.yml                # SAST, Python + JS/TS, weekly cron
│   └── shadoweval-pr.yml         # PR evaluation gate (comments + hard-fail)
├── img/                          # Project screenshots
├── docker-compose.yml            # read_only, cap_drop ALL, no-new-privileges
├── prometheus.yml
├── Makefile
├── PROJECT_BRIEF.md              # Full project reference
├── README.md
└── LICENSE
```
---

## Deployment

**Backend** deployed on **Render**
([`agentops-shadoweval.onrender.com`](https://agentops-shadoweval.onrender.com))
with SQLite on a mounted disk. Environment variables managed through Render's
dashboard: `GROQ_API_KEY`, `HUGGINGFACE_API_KEY`, `USE_REAL_AGENT=True`,
`USE_JUDGE=True`, `USE_REAL_LLM`, `HUGGINGFACE_MODEL`, `GROQ_MODEL`,
`LEADERBOARD_MODELS`, and `ADMIN_API_KEY`. `APP_ENV=production` disables
`/docs`, enables HSTS, and refuses the placeholder admin key on startup.

**Frontend** deployed on **Vercel**
([`agent-ops-shadow-eval.vercel.app`](https://agent-ops-shadow-eval.vercel.app/))
with automatic deploys on every push to main. `VITE_API_BASE_URL` points to
the Render backend URL. CORS is restricted to the Vercel origin via the
backend's `CORS_ORIGINS` env var.

**CI/CD** via GitHub Actions runs on every push to main and every pull request:

- `backend-test` — pytest suite with coverage upload
- `frontend-typecheck` — `tsc --noEmit`
- `backend-audit` — `pip-audit` against `backend/requirements.txt` (hard-fail)
- `frontend-audit` — `npm audit --audit-level=high` (hard-fail)
- `docker-smoke-test` — build both images, boot via compose, verify backend `/health` and the SPA serves `<!doctype html>`
- `codeql` — security-and-quality queries across Python + TS, weekly re-scan

**Container hardening**

- Both images are multi-stage with no build toolchain in the runtime layer
- Backend runs as `appuser` (UID 1001), `python:3.11-slim`, healthcheck via Python stdlib (no curl in runtime)
- Frontend runs under `nginxinc/nginx-unprivileged` (UID 101, port 8080, no root needed)
- Compose services use `read_only: true`, `cap_drop: [ALL]`, `security_opt: no-new-privileges`, with scoped tmpfs for /tmp and nginx cache dirs
- `.dockerignore` in both packages keeps `.env`, `node_modules`, `tests/`, `.git/`, and database files out of the build context

---

## Real Agent Mode

ShadowEval can drive its five personas against a real tool-calling LLM
agent, not just the deterministic random-tool simulator. When
`USE_REAL_AGENT=True`, `traffic_engine` hands each run to an `Agent` that:

1. Receives a persona-aware system prompt plus a user turn.
2. Sends the conversation and every available tool's JSON Schema to the
   configured LLM provider.
3. Executes any tool the model requests via the same `tracked_tool_call`
   path the random mode uses — so every real-agent run emits identical
   OpenTelemetry spans, WebSocket live-feed events, loop-detection safety,
   and SQLite history rows.
4. Appends each tool result back to the transcript and loops until the
   model returns a final text answer, hits `AGENT_MAX_ITERATIONS`, or the
   tracker trips its infinite-loop detector.

### Provider abstraction

Two providers ship behind one `LLMProvider` contract:

| Provider | Tool calling | Why pick it |
|---|---|---|
| **Groq Cloud** (default) | Native, OpenAI-compatible | Fastest open-model inference, generous free tier at [console.groq.com](https://console.groq.com) |
| **HuggingFace** | Prompt-based (JSON fenced block, balanced-brace parser) | Works with any instruction-tuned model; honest fallback when Groq is unavailable |

Add a third provider by subclassing `LLMProvider` in
[`backend/llm_providers.py`](backend/llm_providers.py) — the Agent, tracker,
validator, metrics, and UI all stay unchanged.

### Enable it

```bash
# backend/.env
USE_REAL_AGENT=True
LLM_PROVIDER=groq                       # or "huggingface"
GROQ_API_KEY=gsk_...                    # free at console.groq.com
GROQ_MODEL=llama-3.3-70b-versatile
AGENT_MAX_ITERATIONS=6
AGENT_HTTP_TIMEOUT_SECONDS=20
```

If the provider is unreachable (missing key, outage, timeout), the engine
transparently falls back to random mode and surfaces the reason in the
run's `agent_terminated_reason` field so the dashboard still renders a
complete result — the demo never breaks.

Each `RunResult` now carries `agent_mode`, `agent_provider`, `agent_model`,
`agent_iterations`, `agent_terminated_reason`, and token counts
(`agent_prompt_tokens`, `agent_completion_tokens`, `agent_total_tokens`)
so the UI can show "agent mode on" with per-run provenance.

---

## Cost + Token Tracking

Every evaluation emits real token counts and a real USD cost — not a
random simulated number. The pipeline:

1. **Native-tools providers** (Groq, OpenAI) return `prompt_tokens` and
   `completion_tokens` in every response. The agent trusts those.
2. **Prompt-based providers** (HuggingFace) often omit usage. The agent
   falls back to [`tiktoken`](https://github.com/openai/tiktoken) and
   tokenizes both the pre-call transcript (via
   `count_message_tokens`) and the response body itself. Runs that used
   the fallback are flagged with `tokens_estimated=True` so the UI can
   show "~estimated" on the cost cell.
3. Cost is looked up from
   [`backend/token_metering.py`](backend/token_metering.py)'s `PRICING`
   table — a per-million-token rate for each supported model, keyed
   case-insensitively. Groq's free tier is modeled as `$0`; OpenAI,
   Anthropic, and HuggingFace are set to their published list prices.
   Unknown models fall back to `gpt-4o-mini` rates so cost telemetry is
   **never silently zero**.
4. Random-mode runs still produce a real token count by tokenizing the
   mock tool payloads with tiktoken — they're just priced at the
   fallback rate, so random runs show as "simulator" on the dashboard
   and in Prometheus.

What you see on the surface:

- `RunResult.estimated_cost_usd`, `.agent_total_tokens`, `.agent_model`,
  `.agent_provider`, `.tokens_estimated` returned on every evaluation.
- `/api/v1/stats` returns `total_cost_usd`, `avg_cost_per_run_usd`,
  `total_tokens`, `cost_by_persona`, `cost_by_model`.
- Dashboard shows **Total Cost** and **Total Tokens** stat cards.
- Results table has a sortable **Cost** column; the model name appears
  on hover.
- Compare modal shows a cost delta (lower is better) between any two
  runs — great for "did this model change blow up our bill?".
- Prometheus gets per-provider / per-model counters and a per-run cost
  histogram. See [Prometheus Metrics](#prometheus-metrics).
- Each persona span gains `shadoweval.total_tokens` and
  `shadoweval.estimated_cost_usd` attributes in OpenTelemetry.

To use real paid-provider prices, edit the `PRICING` dict — it's a plain
Python table with per-model entries.

---

## Dataset-Driven Model Leaderboard

Pit multiple LLMs against a public-dataset-style benchmark and get a
ranked leaderboard. One `POST /api/v1/evaluate/dataset` call runs
`N` samples through every model in the roster, grades each answer with
exact-match + token-overlap F1 against the ground truth, scores the
trajectory with the LLM-as-judge rubric, and returns a sorted table —
F1 as the headline metric, cost as the tiebreak so cheaper-better wins.

**The benchmark:** `backend/datasets_data/hotpot_sample.json` ships 15
hand-curated multi-hop QA samples in HotpotQA's schema — each question
requires reading 2+ supporting paragraphs to answer. The loader is
HotpotQA-compatible, so the same code can be pointed at the real dev
set without changes. Samples span `comparison` ("which is taller: X or
Y?") and `bridge` ("the director of Y also directed what 1975 film?")
types, so single-hop retrieval models visibly underperform multi-hop
reasoners on the leaderboard.

**The tool:** `search_wiki(title)` is registered alongside the other
tools and returns Wikipedia-style paragraphs. For dataset runs, each
sample installs its own supporting paragraphs via a `ContextVar` — so
the agent gets exactly the facts needed for its current question and
can't accidentally get help from a different sample's context. Outside
a dataset run the context is empty and `search_wiki` returns a
structured error, so the tool is safe to leave registered globally.

**The runner:**

1. `POST /api/v1/evaluate/dataset` with `{"benchmark": "hotpot", "n": 5}`
   (admin-protected, 1/min rate-limited). Omit `models` to use the
   default roster from `LEADERBOARD_MODELS` in `config.py`, or pass a
   list of `"provider:model:display_name"` strings to override.
2. The runner builds one `LLMProvider` per model via `build_provider`,
   seeds a deterministic sample selection, and fans out
   `N samples × K models` under one `dataset_run_id`.
3. Each (sample × model) run reuses the same Agent + judge pipeline as
   the regular evaluate endpoint, so cost, token, OTel trace, and
   Prometheus instrumentation are identical to a persona run.
4. Every outcome persists to a `dataset_results` row keyed by
   `dataset_run_id`. The `/api/v1/leaderboard/{run_id}` endpoint reads
   them back as a ranked `LeaderboardRow[]` — one row per model with
   `avg_f1`, `exact_match_rate`, `avg_latency_ms`, `total_cost_usd`,
   `avg_judge_score`, and `judge_scored` (null when zero samples
   parsed, so the UI can render "—" instead of a misleading 0.0).

**On the dashboard:** the Model Leaderboard panel sits below the
results table. Pick a benchmark, pick N, hit Run — the ranked table
fills in as the pass completes. A "Past runs" dropdown lets you jump
back to any previous leaderboard run without rerunning it.

**Why this matters for the demo:** it's the difference between saying
"I built an agent harness" and "I benchmarked `llama-3.3-70b` vs
`llama-3.1-8b` vs `gemma2-9b` on HotpotQA-shaped multi-hop QA and the
70B won on F1 but the 8B was 10× cheaper for the same grade." A
reviewer gets one screenshot that answers "does this thing actually
work" and "can you measure what you built?" at the same time.

---

## LLM-as-Judge Rubric Scoring

Every agent run can be graded by a second LLM pass that scores the
trajectory on a four-dimension rubric: `task_completion`,
`tool_efficiency`, `reasoning_quality`, and `hallucination_avoidance`
— plus an overall 1-10 score and a short natural-language reasoning.
This is the pattern every modern eval framework (Ragas, DeepEval,
Braintrust) ships, and it answers the question "was this run actually
good?" without needing a hand-labeled ground truth.

**How it works:**

1. Enable with `USE_JUDGE=True` in `.env`. The judge reuses whatever
   provider the agent would use (Groq by default) so no extra
   credentials are needed — on the free tier it costs $0 per grade.
2. After each agent run completes, `judge.judge_run` sends the user
   prompt, the ordered tool sequence, and the final answer to the
   provider with a strict JSON-only schema prompt.
3. The response is parsed through three strategies in order (pure JSON,
   fenced code block, prose-wrapped balanced braces) so judge works
   across both Groq's native JSON mode and HuggingFace-style
   prompt-based completions. Scores are clamped to `[0, 10]` so a
   hallucinated `"overall_score": 42` can't poison the histogram.
4. Judge cost is tracked **separately** from agent cost on the
   `RunResult` (`judge_cost_usd`) so dashboards can split "work done by
   the agent" from "cost of grading it" — important at scale.
5. A `judge_parsed` boolean distinguishes "never judged" from
   "judge ran but we couldn't use its reply" — the UI shows "—" for
   the former and a tooltip explaining the error for the latter.

**What you see on the surface:**

- `RunResult.judge_overall_score`, `.judge_dimensions`,
  `.judge_reasoning`, `.judge_model`, `.judge_cost_usd`,
  `.judge_parsed`, `.judge_error`.
- `/api/v1/stats` returns `avg_judge_score`, `judge_coverage`,
  `judge_scored_runs`, `judge_total_cost_usd`, and
  `judge_score_by_persona` — all computed over `judge_parsed=1` rows
  only, so failed parses don't drag the mean to zero.
- Dashboard has an **Avg Judge Score** stat card that stays `—` until
  the first parsed score lands.
- Results table has a sortable **Judge** column; hovering a cell
  reveals the full per-dimension breakdown and the judge's reasoning.
- Compare modal shows a judge-score delta between any two runs (n/a
  when either side wasn't judged — a `0` from an unjudged run isn't
  comparable to a real `7`).
- Prometheus gets `judge_score` and `judge_outcome_total`
  (see [Prometheus Metrics](#prometheus-metrics)).
- Each persona span gains `shadoweval.judge_overall_score`,
  `shadoweval.judge_parsed`, `shadoweval.judge_model`, and one
  `shadoweval.judge_dim.<dimension>` attribute per rubric dimension —
  so a Jaeger query like `judge_dim.hallucination_avoidance < 5`
  surfaces exactly the runs where the judge flagged fabrication risk.

---

## Distributed Tracing

Every HTTP request, persona run, and tool call is wrapped in an OpenTelemetry
span. The span tree is correlated by `shadoweval.run_id` so you can follow a
single evaluation across its tool trajectory:

```
POST /api/v1/evaluate                        (auto-instrumented)
└── persona.power_user      run_id=<uuid>
    ├── tool.query_database execution_time_ms=42
    ├── tool.query_llm      execution_time_ms=180
    └── tool.financial_calculator status=success
```

Each persona span carries `efficiency_score`, `hallucination_risk`,
`tool_calls`, `latency_ms`, and `task_completed` as attributes. When the
real agent loop is active, the span also records `shadoweval.mode`,
`shadoweval.agent_provider`, `shadoweval.agent_model`,
`shadoweval.agent_iterations`, and `shadoweval.agent_terminated_reason`
so dashboards can slice latency by provider, filter by termination
reason, or compare model performance by persona without parsing logs.

Enable by setting in `.env`:
```
OTEL_ENABLED=True
OTEL_SERVICE_NAME=shadoweval-backend
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318   # Jaeger, Tempo, or OTLP collector
OTEL_CONSOLE_EXPORT=False                           # True streams spans to stdout
```

Quick local view with Jaeger:
```
docker run -d --name jaeger \
  -e COLLECTOR_OTLP_ENABLED=true \
  -p 16686:16686 -p 4318:4318 \
  jaegertracing/all-in-one:latest
# → open http://localhost:16686
```

---

## PR Evaluation Gate

Every pull request runs a persona evaluation against the deployed backend and
posts a markdown table as a PR comment (score vs rolling baseline, latency,
hallucination risk, verdict). On a hard regression the check fails.

Set the following in **Repository settings → Secrets and variables → Actions**:

- `vars.SHADOWEVAL_API_URL` — URL of the deployed backend (e.g. `https://agentops-shadoweval.onrender.com`).
- `vars.SHADOWEVAL_PERSONAS` — optional, comma-separated. Defaults to
  `power_user,skeptical_auditor`.
- `vars.SHADOWEVAL_FAIL_ON_REGRESSION` — set to `true` to block merges on
  regression. Defaults to `false` (report-only).

Workflow: [`.github/workflows/shadoweval-pr.yml`](.github/workflows/shadoweval-pr.yml).
CLI (stdlib-only Python): [`scripts/pr_eval.py`](scripts/pr_eval.py).

---

## Screenshots

### Dashboard
![Dashboard](img/dashboard.png)

### Evaluation History
![Evaluation History](img/evaluation_history.png)

### Performance Metrics
![Performance Metrics](img/performance_metrics.png)

---
## License

MIT