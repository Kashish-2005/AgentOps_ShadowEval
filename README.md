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

- **Frontend:** https://agent-ops-shadow-eval.vercel.app/
- **Backend API:** https://agentopsshadoweval-production.up.railway.app
- **API Docs:** https://agentopsshadoweval-production.up.railway.app/docs

---

## What is AgentOps-ShadowEval?

AgentOps-ShadowEval is a production-oriented evaluation framework for
LLM-powered agents. Instead of only measuring final answers, it evaluates
how an agent reaches those answers — tracking tool usage, execution flow,
latency, hallucination risk, and behavioral efficiency across a complete
agent trajectory.

The framework simulates five distinct user personas with different interaction
styles and risk tolerances, records complete execution trajectories through
a trajectory tracker, integrates real HuggingFace inference
(facebook/bart-large-cnn) alongside deterministic mock tools, persists
evaluation history in SQLite with WAL mode for concurrent write safety,
exposes Prometheus metrics for observability, and provides a React dashboard
for real-time visualization. Real users can also submit their own prompts
directly through the custom evaluation endpoint.

---

## Architecture

```mermaid
graph TD
    A[Personas] --> B[Traffic Engine]

    subgraph Tools
        T1[query_database mock]
        T2[financial_calculator mock]
        T3[query_llm HuggingFace]
    end

    B --> T1
    B --> T2
    B --> T3

    T1 --> C[Trajectory Tracker]
    T2 --> C
    T3 --> C

    C --> D[Validator]
    D --> E[FastAPI Backend]

    E --> F[(SQLite)]
    E --> G[Prometheus]
    E --> H[React Dashboard]

    H -->|Custom Prompt| E
```

---

## Tech Stack

**Backend:** Python 3.11, FastAPI, Pydantic v2, aiosqlite, aiohttp,
prometheus-client, python-json-logger

**Frontend:** React 18, TypeScript, Recharts, Framer Motion

**Infrastructure:** Docker, Docker Compose, GitHub Actions CI,
Prometheus, Railway, Vercel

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

| Metric | Type | Description |
|--------|------|-------------|
| agent_execution_latency_seconds | Histogram | End-to-end latency per persona run, labeled by persona |
| api_error_total | Counter | Total API errors, labeled by error type and endpoint |
| estimated_usd_cost_total | Gauge | Cumulative estimated USD cost based on token usage |
| active_evaluations | Gauge | Number of evaluations currently in progress |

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
# 31 tests covering tools, tracker, and validator
```

---
## Project Structure

```text
AgentOps-ShadowEval/
├── backend/
│   ├── api.py                    # FastAPI API endpoints
│   ├── config.py                 # Application configuration
│   ├── database.py               # SQLite database operations
│   ├── logging_config.py         # Structured logging configuration
│   ├── personas.py               # Persona definitions
│   ├── tools.py                  # Simulated and LLM tool implementations
│   ├── tracker.py                # Tool trajectory tracking & loop detection
│   ├── traffic_engine.py         # Evaluation orchestration engine
│   ├── validator.py              # Evaluation scoring & risk analysis
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── pyproject.toml
│   ├── .env.example
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── conftest.py
│   │   ├── test_tools.py
│   │   ├── test_tracker.py
│   │   └── test_validator.py
│   └── shadoweval.db             # SQLite database (generated locally)
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/           # UI components
│   │   ├── hooks/                # Custom React hooks
│   │   ├── types/                # TypeScript types
│   │   ├── utils/                # API client & helper utilities
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
│
├── img/                          # Project screenshots
├── .github/
│   └── workflows/
│       └── ci.yml                # GitHub Actions CI pipeline
├── docker-compose.yml
├── prometheus.yml
├── Makefile
├── README.md
└── LICENSE
```
---

## Deployment

**Backend** deployed on Railway with SQLite persisted to a mounted `/data`
volume. Environment variables managed through Railway's dashboard including
`HUGGINGFACE_API_KEY`, `USE_REAL_LLM`, and `HUGGINGFACE_MODEL`.

**Frontend** deployed on Vercel with automatic deploys on every push to main.
`VITE_API_BASE_URL` points to the Railway backend URL.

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

Each persona span also carries `efficiency_score`, `hallucination_risk`,
`tool_calls`, `latency_ms`, and `task_completed` as attributes, so dashboards
can slice latency by persona or filter by score without parsing logs.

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

- `vars.SHADOWEVAL_API_URL` — URL of the deployed backend (e.g. the Railway URL).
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