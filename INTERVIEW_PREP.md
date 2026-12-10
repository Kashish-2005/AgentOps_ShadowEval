# Interview / Viva Prep — AgentOps-ShadowEval

Plain-English answers you can actually say out loud. For the dense,
technical reference see `PROJECT_BRIEF.md`.

**Golden rule:** always end answers with a concrete example from the
project, not just theory.

---

## Part 1 — The basics (first 2 minutes of any conversation)

### Q: In one sentence, what is this project?
"It's an evaluation harness for AI agents — I test LLM-powered assistants
by running different user personas against them, grading the results on
how well they used tools and whether the answers were correct, and
ranking models side by side on a leaderboard."

### Q: Why did you build it?
"Companies are shipping AI agents into production without knowing how
they behave under weird users or when the model changes. I built a
tool that runs an agent through five different personality types and
a public-style benchmark, so you can spot regressions *before* users
do — like a unit test suite, but for LLM behaviour."

### Q: What's the real-world problem it solves?
"When an engineering team swaps `llama-3.3-70b` for `llama-3.1-8b` to
save cost, there's no way today to know if they just broke 20% of
cases. This project catches that: it runs the same prompts across
both models, grades them with F1 + an LLM judge, and shows you the
delta. If the new model regresses, the PR fails CI automatically."

### Q: If I only have 30 seconds, pitch it.
"AgentOps-ShadowEval runs five synthetic user personas AND a multi-hop
QA benchmark against a real tool-calling LLM agent, ranks models on a
leaderboard with F1 + exact-match + LLM-as-judge scores, tracks real
tokens and dollar cost per model, streams live events to a dashboard,
and runs a scheduled canary with regression alerts and a GitHub PR
gate — containerized, scanned, and deployed to Vercel + Render."

---

## Part 2 — How the agent part works

### Q: What is "an agent" in this project?
"It's an LLM that can call tools. The model reads the user's question,
picks a tool (like a database query), reads the result, and either
calls another tool or writes a final answer. My agent uses Groq's
native tool-calling API — same pattern as OpenAI function calling,
just faster and free."

### Q: What tools does the agent have?
"Four: `query_database` (fake rows from users/orders), `financial_calculator`
(sum, average, compound interest), `query_llm` (sends text to a
HuggingFace model), and `search_wiki` (returns Wikipedia-style
paragraphs for the leaderboard benchmark questions)."

### Q: What's a "persona"?
"A persona is a simulated user with a specific style — a skeptical
auditor who asks for proof, a frustrated customer who types in caps,
a power user who chains complex requests, a naive first-timer with
irrelevant context, and an adversarial tester who tries to break
things. Each one triggers different agent behaviour, so you catch
bugs the happy-path never shows."

### Q: Walk me through what happens when I click "Evaluate" on the dashboard.
"Six steps:
1. Frontend sends `POST /api/v1/evaluate` with the persona name.
2. Backend loads that persona, builds a system prompt describing their
   style, picks the user's chosen LLM provider (Groq by default).
3. Agent loop runs: model picks a tool → tool executes → result goes
   back to model → repeat. Capped at 6 iterations so a confused model
   can't spin forever.
4. Every tool call is tracked — tool name, timing, success/error,
   trajectory. A loop detector trips if the model calls the same tool
   4 times in a row.
5. After the agent finishes, an LLM-as-judge pass grades the trajectory
   on four dimensions. The whole thing is saved to SQLite.
6. The result streams back to the dashboard over WebSocket, the row
   appears in the table, Prometheus counters update."

### Q: What if the LLM goes into a loop?
"I built a `TrajectoryTracker` that counts consecutive identical tool
calls. If the same tool is called 4 times in a row (configurable),
it raises `InfiniteLoopError`, the run terminates with
`terminated_reason='loop_detected'`, and the dashboard shows it as a
failed evaluation. This is important because a buggy model could
burn through your API budget forever otherwise."

---

## Part 3 — How evaluation works

### Q: What do you actually score?
"Five things per run:
- **Efficiency score** (1-10): how few tool calls got the job done
- **Hallucination risk** (low/medium/high): a heuristic based on
  payload shape and success rate
- **Success rate**: fraction of tool calls that returned `success`
- **Loop detected**: did the model get stuck
- **Judge score** (1-10): a second LLM grades the whole trajectory"

### Q: What's "LLM-as-judge"?
"After the agent finishes, I send the question, the tool sequence it
used, and its final answer to a *second* LLM call with a strict
JSON-only prompt asking for a rubric score. I get back four
dimensions — task completion, tool efficiency, reasoning quality,
hallucination avoidance — plus an overall 1-10 and a short reason.
This is the pattern Ragas, DeepEval, Braintrust all use."

### Q: Why four dimensions and not one?
"Because 'overall quality' is too blurry to act on. If a model gets a
`5/10` overall, you don't know whether it failed the task or just used
too many tools. With four axes, you can see 'fine on reasoning,
terrible on efficiency' — now you know where to fix."

### Q: What if the judge gives bogus JSON?
"The parser tries three strategies in order: pure JSON, fenced code
block, then a balanced-brace scanner. If all three fail, it returns
`JudgeScore(parsed=False, error='...')` — the run is never lost.
Downstream, the dashboard shows `—` instead of `0`, so a failed judge
doesn't pollute the average."

### Q: Scores are clamped between 0 and 10. Why?
"Models sometimes hallucinate out-of-range numbers like `42`. If I
observed that in the Prometheus histogram, one bad response could
blow out the chart. The clamp is cheap insurance."

---

## Part 4 — The leaderboard (the demo centrepiece)

### Q: What does the leaderboard do?
"I put three Groq models side by side on the same benchmark questions.
For each one I compute: F1 score vs ground truth, exact-match rate,
average latency, total cost, and average judge score. Then I rank
them. One `POST /evaluate/dataset` call fires 15 agent runs + 15
judge calls and comes back with a sorted table."

### Q: What's the benchmark?
"It's 15 hand-curated multi-hop QA questions in HotpotQA's exact
format — things like 'In what year did the company that produced the
iPhone release its first personal computer?' Each question needs the
agent to read 2+ Wikipedia-style paragraphs to answer, so it tests
retrieval AND reasoning, not just memorization."

### Q: Why hand-curated and not real HotpotQA?
"The real HotpotQA dev set is ~500 MB — too big to ship with the
repo and too slow for CI. My JSON file uses HotpotQA's exact schema,
so if someone wanted to swap in the real one later it's a one-file
change. For the demo, 15 well-chosen samples give a believable
F1 spread between models."

### Q: What's F1 score in plain terms?
"It's a 0-1 number that measures how many words the agent's answer
shared with the ground truth. 1.0 = perfect match. 0.0 = no overlap.
It's forgiving in a way exact-match isn't — if the ground truth is
'Tokyo' and the agent says 'The capital is Tokyo,' exact-match gives
0 but F1 gives about 0.5. You want both because they tell you
different things."

### Q: Why did the 20B model beat the 120B on your first run?
"Because for these specific questions, the smaller model gave shorter
answers that matched the ground-truth style better. On
'what year did Apple release its first PC', the 20B said `1976` while
the 120B wrote a paragraph. F1 rewards tight, correct answers — so
bigger isn't always better. That's the whole point of building this:
you can measure the trade-off instead of guessing."

### Q: How do you stop one sample's paragraphs from leaking into another?
"Each sample installs its own paragraphs via a Python `ContextVar`
when the run starts, and tears it down in a `try/finally`. So
`search_wiki('Eiffel Tower')` returns different content depending on
which sample is active, and the scope never leaks. If someone forgot
to install context, the tool returns a structured error instead of
crashing — the model can self-correct."

---

## Part 5 — Observability (why this isn't just logging)

### Q: What's the difference between logging and this?
"Logging is one-way: you write text to a file. This is a closed loop:
emit events → persist → score → baseline → alert → visualize. Plus
my trajectories are typed data (`tool_sequence` is a JSON array), not
free-form strings — so I can query them. I can ask 'which runs took
more than 3 tool calls to answer?' in a single SQL query."

### Q: What Prometheus metrics do you expose?
"Seven series:
- `agent_execution_latency_seconds` — histogram per persona
- `api_error_total` — counter per error type + endpoint
- `estimated_usd_cost_total` — cumulative cost, labeled by provider + model
- `llm_tokens_total` — labeled by provider + model + kind (prompt/completion)
- `run_cost_usd` — per-run cost distribution histogram
- `judge_score` — histogram, labeled by persona + judge model
- `judge_outcome_total` — counter: parsed vs unparseable"

### Q: What's OpenTelemetry giving you here?
"Distributed trace spans. Every HTTP request, every persona run,
every tool call is wrapped in a span, and they're nested by `run_id`.
So in Jaeger I can click one evaluation and see the whole tool
trajectory as a tree, with timings. Judge dimensions are per-span
attributes, so I can query 'show me all runs where
`judge_dim.hallucination_avoidance < 5`' — exactly the fabrication-
prone runs."

### Q: What's a canary run?
"It's a scheduled baseline evaluation that re-runs every hour (or
whatever interval you set). After each one, it compares to the last
50 runs of that persona. If efficiency dropped below 80% of the
median, or a loop appeared, or risk jumped to HIGH — it fires a
webhook alert. Same regression rule is reused by the GitHub PR gate,
so a bad commit fails CI automatically."

---

## Part 6 — Infrastructure & deployment

### Q: What's the full tech stack?
"**Backend**: FastAPI, Pydantic v2, aiosqlite (SQLite in WAL mode),
APScheduler, slowapi for rate limiting, prometheus_client, OpenTelemetry,
aiohttp. **Frontend**: React 19, Vite, TypeScript, Framer Motion.
**Infra**: Docker Compose with non-root containers + read-only
rootfs, GitHub Actions for CI, Render + Vercel for deploy.
**LLM**: Groq free-tier with HuggingFace fallback."

### Q: Why FastAPI over Flask or Django?
"FastAPI is async-first, Pydantic-native (one source of truth for
request/response schemas), and gives me automatic OpenAPI docs and
WebSocket support out of the box. Flask would need a bunch of plugins
for the same feature set; Django is way too heavy for a pure API."

### Q: SQLite in production? Really?
"Yes, deliberately. Data volume is low (one row per run), reads are
append-only, and WAL mode gives safe concurrent readers. For a demo
on free-tier infra it's perfect — no extra service to manage. The
DAL is isolated in `database.py`, so moving to Postgres is a
one-day job if we scale beyond single-node."

### Q: Why Groq?
"Three reasons: (1) It's free, no credit card. (2) It supports native
OpenAI-style tool calling, so I don't need prompt-based parsing
tricks. (3) It's the fastest inference I've used — single-digit-ms
first token. Makes the live-feed demo feel snappy."

### Q: What's deployed, and where?
"Backend on **Render** — Python 3.12 slim container, uvicorn, env
vars set in the Render dashboard, SQLite on a persistent disk.
Frontend on **Vercel** — static Vite build, `VITE_API_BASE_URL`
pointed at the Render URL. Both deploy from the `main` branch on
push."

### Q: What's in CI?
"Six jobs: backend pytest with coverage upload (215 tests), frontend
`tsc --noEmit`, `pip-audit`, `npm audit` (both hard-fail on high),
Docker smoke test that builds both images + hits `/health`, and
CodeQL weekly for security-and-quality."

---

## Part 7 — "Behind the scenes" stories

### Q: What was the hardest bug you fixed?
"Early on, `tracked_tool_call` was an `@asynccontextmanager`, but I
awaited it as a plain coroutine. Python silently discards the async
generator when you do that — so my tracker's `record()` never ran.
Every evaluation showed `total_tool_calls=0` and sub-millisecond
latencies, which was obviously impossible. The fix was to drop the
decorator and make it a regular `async def`. I caught it because I
noticed latencies couldn't physically be that fast — real HTTP calls
were happening, so where did the time go."

### Q: What about security?
"Nine things: timing-safe admin-key comparison (hashes before
compare so key length doesn't leak), security headers middleware,
HSTS in production, explicit CORS allowlist, slowapi rate limits
per endpoint, docs disabled in prod, non-root containers with
read-only rootfs + `cap_drop: ALL` + `no-new-privileges`, pip-audit
+ npm audit + CodeQL in CI, `.dockerignore` so `.env` and test DBs
never enter images."

### Q: Why build the LLM provider abstraction yourself instead of using LangChain?
"Three reasons: (1) The contract I need is tiny —
`chat(messages, tools) → ChatResponse` — and LangChain's surface is
huge. (2) LangChain wraps responses in ways that make token
attribution harder, which matters for the cost-tracking story. (3)
Writing 200 lines myself means the code is readable in one pass
by a reviewer, and 'provider-agnostic LLM abstraction' on my resume
is literally true instead of being a wrapper around someone else's
wrapper."

---

## Part 8 — Future work (interviewers love this)

### Q: Known limitations?
"Honest list: (1) No persistent disk on Render free tier — SQLite
resets per deploy. Fix: Postgres. (2) Personas are synthetic, not
sampled from real production transcripts. (3) Hallucination
heuristic is shallow — the judge rubric + leaderboard F1 are my
real signals now. (4) Single-tenant — admin key is one shared
secret. (5) Cost is tracked but not capped — no kill switch.
(6) Canary doesn't gate on cost regression yet."

### Q: Give me two weeks, what do you add?
"In order:
1. Point the benchmark loader at real HotpotQA dev set
2. Cost ceiling that halts calls when monthly budget crossed
3. Postgres migration behind the same DAL
4. NLI-based semantic hallucination check on top of F1
5. Wire judge `hallucination_avoidance` + leaderboard F1 regressions
   into the canary rule
6. Per-user API keys"

### Q: What's the most impressive thing in the repo?
"Depends who's asking. For a backend interviewer — the fact that
cost, judge, and leaderboard were all added as backward-compatible
migrations with idempotent `PRAGMA table_info` guards, so the same
code handles fresh installs and upgrades the same way. For an AI/ML
interviewer — the dataset-driven leaderboard with per-model F1
ranking. For a DevOps interviewer — the PR gate that re-runs the
regression rule in CI and auto-updates its comment."

---

## Part 9 — Tricky questions (prepare for these)

### Q: Why not just use LangSmith / Braintrust / Helicone?
"Those are trace *viewers*. ShadowEval is a trace *generator* (the
persona engine + benchmark) plus a trace scorer plus a regression
gate. You'd use LangSmith for ad-hoc inspection. You'd use something
like ShadowEval to *decide whether to ship a change* — that's the
gap I filled."

### Q: Isn't a benchmark of 15 samples too small?
"For the demo, yes — the real HotpotQA dev set has 7,400 examples.
But the point of these 15 was to prove the pipeline end-to-end:
loader, tool context scoping, F1/EM grading, per-model fanout,
leaderboard aggregation, UI. Pointing it at the real dataset is a
one-file swap — the schema is identical."

### Q: Judge model grades its own trajectories — is that biased?
"Yes, it's called self-preferencing bias. In the current demo the
agent and judge use the same Groq model, so a `9/10` judge score is
suspicious if the agent gave a wrong answer. In production you'd
use a stronger judge from a different family — like Claude or
GPT-4 — and keep the agent model for speed. The architecture
supports this today: `judge_run` takes any `LLMProvider`."

### Q: Your F1 scores are low. Does the project actually work?
"The F1 is low because: (a) my ground truths are terse like 'Tokyo'
while the agents produce fuller sentences, and (b) I'm running on
smaller models. The *pipeline* is working — latency, cost, and
judge scores are all real, the ranking order makes sense, and the
120B vs 20B result is a legitimate finding. Swap in Claude Sonnet
or GPT-4 and F1 jumps to 0.7+ immediately."

### Q: What would scare you about shipping this to a real customer?
"Three things: (1) The admin key is one shared secret — a real
multi-tenant deploy needs per-user auth. (2) The cost cap doesn't
exist yet — a runaway benchmark could rack up a bill. (3) SQLite is
fine for single-node but doesn't scale to multi-region. I'd fix all
three before I'd call this 'production-ready'."

---

## Cheat sheet — numbers to memorize

| Thing | Number |
|---|---|
| Lines of backend Python | ~4,500 |
| Backend tests | 215 |
| Personas | 5 |
| Rubric dimensions | 4 |
| Agent max iterations | 6 |
| Loop detector threshold | 4 |
| Benchmark samples (curated) | 15 |
| Default leaderboard models | 3 |
| Prometheus series | 7 |
| Rate limit `/evaluate` | 10/min |
| Rate limit `/evaluate/batch` | 2/min |
| Rate limit `/evaluate/dataset` | 1/min |

---

## If you only remember three things

1. **"It catches agent regressions before they hit production"** —
   that's the one-sentence value prop.
2. **The leaderboard is the demo** — F1 + cost + judge score side by
   side, three models, hand-curated multi-hop QA. Show the screenshot.
3. **Everything is wired end-to-end** — Prometheus, OTel, canary, PR
   gate, Docker, CI/CD, Render + Vercel. Each piece earns its place.
