#!/usr/bin/env python3
"""
pr_eval.py — ShadowEval PR gate.

Invoked by .github/workflows/shadoweval-pr.yml on every pull request.

For each configured persona it:
  1. POSTs /api/v1/evaluate to the live backend.
  2. GETs /api/v1/canary/baseline/<persona> to pull the rolling median.
  3. Classifies the result as pass / warn / regression using the same
     rules the canary scheduler applies.
  4. Renders a single markdown table that the workflow attaches to the PR.

Uses stdlib only so the GitHub runner needs no `pip install`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

COMMENT_MARKER = "<!-- shadoweval-pr -->"
DEFAULT_PERSONAS = "power_user,skeptical_auditor"
DEFAULT_RATIO = 0.8

# Exit codes
EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_INFRA = 2  # backend unreachable; do not fail the PR


@dataclass
class PersonaResult:
    persona_key: str
    display_name: str
    score: int
    latency_ms: float
    risk: str
    loop: bool
    baseline_median: float | None
    baseline_sample: int
    verdict: str  # "pass" | "warn" | "regression"
    reasons: list[str]


def _http(url: str, method: str, body: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def health(api: str) -> bool:
    try:
        _http(f"{api.rstrip('/')}/health", "GET", timeout=10)
        return True
    except Exception:
        return False


def evaluate(api: str, persona: str) -> dict[str, Any]:
    return _http(
        f"{api.rstrip('/')}/api/v1/evaluate",
        "POST",
        {"persona_name": persona, "concurrency_limit": 1},
        timeout=60,
    )


def baseline(api: str, persona: str) -> dict[str, Any] | None:
    try:
        return _http(
            f"{api.rstrip('/')}/api/v1/canary/baseline/{persona}",
            "GET",
            timeout=20,
        )
    except Exception:
        return None


def classify(
    run: dict[str, Any], base: dict[str, Any] | None, ratio: float
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    score = run["evaluation"]["efficiency_score"]
    loop = bool(run.get("loop_detected"))
    risk = run["evaluation"].get("hallucination_risk", "low")

    if risk == "high":
        reasons.append("hallucination risk = high")

    if base and base.get("reliable"):
        median = float(base["efficiency_median"])
        threshold = median * ratio
        if score < threshold:
            reasons.append(
                f"score {score} < {threshold:.1f} ({int(ratio * 100)}% of baseline median {median})"
            )
        if loop and float(base.get("loop_rate", 0)) < 0.1:
            reasons.append("loop detected (baseline loop rate < 10%)")
    elif loop:
        reasons.append("loop detected (baseline unreliable)")

    if reasons:
        return "regression", reasons
    if base is None or not base.get("reliable"):
        return "warn", ["baseline unreliable — this is a probe, not a gate"]
    return "pass", ["within baseline"]


def _verdict_emoji(v: str) -> str:
    return {"pass": "PASS", "warn": "WARN", "regression": "FAIL"}[v]


def render_markdown(results: list[PersonaResult], api: str, head_sha: str) -> str:
    regressions = sum(1 for r in results if r.verdict == "regression")
    warns = sum(1 for r in results if r.verdict == "warn")

    if regressions > 0:
        headline = f"**{regressions} regression{'s' if regressions > 1 else ''} detected.**"
    elif warns > 0:
        headline = f"{warns} warning{'s' if warns > 1 else ''} — no hard regressions."
    else:
        headline = "All personas within baseline."

    header = (
        f"{COMMENT_MARKER}\n"
        "### ShadowEval — Persona evaluation\n\n"
        f"{headline}\n\n"
    )

    table = [
        "| Persona | Score | Baseline | Δ | Latency | Risk | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        delta = (
            f"{r.score - r.baseline_median:+.1f}"
            if r.baseline_median is not None
            else "—"
        )
        base_str = (
            f"{r.baseline_median:.1f} · n={r.baseline_sample}"
            if r.baseline_median is not None
            else f"n={r.baseline_sample}"
        )
        table.append(
            f"| {r.display_name} | {r.score}/10 | {base_str} | {delta} | {r.latency_ms:.0f} ms | {r.risk} | {_verdict_emoji(r.verdict)} |"
        )

    details = "\n<details>\n<summary>Reasons</summary>\n\n"
    for r in results:
        details += f"**{r.display_name}** · {r.verdict}\n"
        for reason in r.reasons:
            details += f"- {reason}\n"
        details += "\n"
    details += "</details>\n"

    footer = (
        f"\n<sub>Backend: `{api}` · head: `{head_sha[:7] if head_sha else 'n/a'}`</sub>\n"
    )

    return header + "\n".join(table) + "\n" + details + footer


def run_eval(api: str, persona_keys: list[str], ratio: float) -> list[PersonaResult]:
    results: list[PersonaResult] = []
    for key in persona_keys:
        print(f"→ evaluating persona={key}", file=sys.stderr)
        run = evaluate(api, key)
        time.sleep(0.2)  # be polite to the rate limiter
        base = baseline(api, key)
        verdict, reasons = classify(run, base, ratio)
        results.append(
            PersonaResult(
                persona_key=key,
                display_name=run.get("persona_display_name") or key,
                score=run["evaluation"]["efficiency_score"],
                latency_ms=float(run["latency_ms"]),
                risk=str(run["evaluation"].get("hallucination_risk", "low")),
                loop=bool(run.get("loop_detected")),
                baseline_median=(
                    float(base["efficiency_median"]) if base else None
                ),
                baseline_sample=(int(base["sample_size"]) if base else 0),
                verdict=verdict,
                reasons=reasons,
            )
        )
    return results


def write_outputs(markdown: str, out_path: str | None) -> None:
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(markdown)
        print(f"wrote comment body to {out_path}", file=sys.stderr)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(markdown)
                f.write("\n")
        except OSError as e:
            print(f"warning: could not write job summary: {e}", file=sys.stderr)


def _unreachable_comment(api: str) -> str:
    return (
        f"{COMMENT_MARKER}\n"
        "### ShadowEval — Persona evaluation\n\n"
        f"Backend `{api}` was unreachable. Skipping the gate.\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--personas", default=DEFAULT_PERSONAS)
    parser.add_argument("--ratio", type=float, default=DEFAULT_RATIO)
    parser.add_argument("--markdown-out", default="shadoweval-comment.md")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 if any persona regresses.",
    )
    args = parser.parse_args()

    api = args.api_url.strip()
    persona_keys = [p.strip() for p in args.personas.split(",") if p.strip()]
    head_sha = os.environ.get("GITHUB_SHA", "")

    if not health(api):
        md = _unreachable_comment(api)
        write_outputs(md, args.markdown_out)
        print("backend unreachable — skipping gate", file=sys.stderr)
        return EXIT_INFRA

    try:
        results = run_eval(api, persona_keys, args.ratio)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:200]
        md = (
            f"{COMMENT_MARKER}\n"
            "### ShadowEval — Persona evaluation\n\n"
            f"Backend returned {e.code}: `{body}`\n"
        )
        write_outputs(md, args.markdown_out)
        return EXIT_INFRA

    md = render_markdown(results, api, head_sha)
    write_outputs(md, args.markdown_out)

    regressed = any(r.verdict == "regression" for r in results)
    if regressed and args.fail_on_regression:
        return EXIT_REGRESSION
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
