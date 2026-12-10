"""
Module: benchmarks.py
Project: AgentOps-ShadowEval

Loads multi-hop QA benchmarks for dataset-driven evaluation runs.

A benchmark is a list of :class:`BenchmarkSample` instances. Each sample has a
question, a short-form ground-truth answer, and a list of supporting
paragraphs the agent is allowed to see via the ``search_wiki`` tool. The
on-disk JSON schema mirrors HotpotQA so the same loader can later be pointed
at the real public dev set without code changes.

Samples shipped here are hand-authored and verified — small enough to live in
the repo and run in CI, big enough to produce a meaningful per-model
leaderboard. See ``datasets_data/hotpot_sample.json``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


_BENCHMARKS_DIR = Path(__file__).parent / "datasets_data"


@dataclass(frozen=True)
class WikiParagraph:
    """One supporting paragraph the agent can retrieve by title."""

    title: str
    text: str


@dataclass(frozen=True)
class BenchmarkSample:
    """One benchmark question + its ground truth + its retrievable paragraphs."""

    id: str
    question: str
    answer: str
    type: str
    supporting_titles: tuple[str, ...]
    context: tuple[WikiParagraph, ...] = field(default_factory=tuple)

    def paragraphs_by_title(self) -> dict[str, str]:
        """Lowercase-keyed lookup so title matching is forgiving."""
        return {p.title.lower(): p.text for p in self.context}


class BenchmarkNotFoundError(FileNotFoundError):
    """Raised when the requested benchmark JSON isn't on disk."""


_REGISTERED: dict[str, str] = {
    "hotpot_curated_v1": "hotpot_sample.json",
    # Alias the short name a frontend/user is likely to type.
    "hotpot": "hotpot_sample.json",
}


def _resolve_path(name: str) -> Path:
    key = name.strip().lower()
    filename = _REGISTERED.get(key)
    if filename is None:
        raise BenchmarkNotFoundError(
            f"Unknown benchmark {name!r}. "
            f"Available: {sorted(set(_REGISTERED.keys()))}"
        )
    return _BENCHMARKS_DIR / filename


def load_benchmark(name: str = "hotpot") -> list[BenchmarkSample]:
    """Load and parse a benchmark JSON file into a list of samples."""
    path = _resolve_path(name)
    if not path.is_file():
        raise BenchmarkNotFoundError(f"Benchmark file missing: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    samples_raw = raw.get("samples", [])
    if not isinstance(samples_raw, list):
        raise ValueError(f"Benchmark {name!r} has no 'samples' list")

    out: list[BenchmarkSample] = []
    for entry in samples_raw:
        try:
            paragraphs = tuple(
                WikiParagraph(title=c["title"], text=c["text"])
                for c in entry.get("context", [])
            )
            out.append(
                BenchmarkSample(
                    id=str(entry["id"]),
                    question=str(entry["question"]),
                    answer=str(entry["answer"]),
                    type=str(entry.get("type", "unknown")),
                    supporting_titles=tuple(
                        str(t) for t in entry.get("supporting_titles", [])
                    ),
                    context=paragraphs,
                )
            )
        except KeyError as e:
            logger.warning(
                "Skipping malformed sample in %s: missing key %s", name, e
            )
    return out


def list_benchmarks() -> list[str]:
    """Human-readable benchmark names registered in this module."""
    # Return canonical names only, hiding the duplicate 'hotpot' alias.
    seen: set[str] = set()
    out: list[str] = []
    for name, fname in _REGISTERED.items():
        if fname in seen:
            continue
        seen.add(fname)
        out.append(name)
    return out


# ── Grading ────────────────────────────────────────────────────────────────


_ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")


def normalize_answer(s: str) -> str:
    """HotpotQA-style answer normalization.

    Lowercases, strips articles (a / an / the), removes punctuation, and
    collapses whitespace. This is the same recipe used by the official
    HotpotQA scorer so F1/EM here are comparable to published numbers.
    """
    s = s.lower()
    s = _PUNCT_RE.sub(" ", s)
    s = _ARTICLE_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def exact_match(predicted: str, ground_truth: str) -> bool:
    """True iff the normalized prediction equals the normalized ground truth."""
    return normalize_answer(predicted) == normalize_answer(ground_truth)


def f1_score(predicted: str, ground_truth: str) -> float:
    """Token-overlap F1 between normalized prediction and ground truth.

    Returns 0.0 when both strings are empty after normalization (nothing to
    compare), 1.0 when both are non-empty and identical, and the standard
    bag-of-tokens F1 otherwise.
    """
    pred_tokens = normalize_answer(predicted).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gt_tokens:
        return 0.0
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = _bag_intersection(pred_tokens, gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def _bag_intersection(a: Iterable[str], b: Iterable[str]) -> dict[str, int]:
    from collections import Counter

    return dict((Counter(a) & Counter(b)).items())
