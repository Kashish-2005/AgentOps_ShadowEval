"""
Module: validator.py
Project: AgentOps-ShadowEval

This module provides validation and evaluation logic for agent trajectories.
It assesses task completion, efficiency, hallucination risks, and structural
integrity based on the logs collected by the TrajectoryTracker.
"""

from enum import Enum
from typing import TYPE_CHECKING
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from tracker import TrajectoryTracker


class HallucinationRisk(str, Enum):
    """Enumeration of potential hallucination risk levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class EvaluationReport(BaseModel):
    """
    Final evaluation report schema for a single agent trajectory.
    """
    task_completed: bool
    efficiency_score: int = Field(ge=1, le=10)
    loop_detected: bool
    hallucination_risk: HallucinationRisk
    total_tool_calls: int
    persona_name: str
    latency_ms: float
    notes: list[str]
    success_rate: float = 0.0
    risk_factors: list[str] = []


# Required keys per tool. Missing any one of these makes a payload malformed.
_TOOL_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "query_database": ("table",),
    "financial_calculator": ("operation", "values"),
    "query_llm": ("prompt",),
}


def evaluate(
    tracker: "TrajectoryTracker",
    persona_name: str,
    latency_ms: float,
    loop_detected: bool,
) -> EvaluationReport:
    """
    Evaluates an agent's trajectory and returns a structured report.
    """
    logs = tracker.get_logs()
    total_calls = len(logs)
    success_count = sum(1 for log in logs if log.response_status == "success")
    success_rate = round(success_count / total_calls, 3) if total_calls > 0 else 0.0

    notes: list[str] = []

    # 1. Task completion
    task_completed = False
    if logs:
        task_completed = logs[-1].response_status == "success"
        status_msg = "Task reached success state." if task_completed else "Task failed in terminal state."
    else:
        status_msg = "No tool calls were recorded."
    notes.append(f"Task Completion: {status_msg}")

    # 2. Efficiency score
    efficiency_score = max(1, 10 - total_calls)
    notes.append(f"Efficiency: Score of {efficiency_score} based on {total_calls} tool calls.")

    # 3. Hallucination risk
    risk = HallucinationRisk.LOW
    risk_factors: list[str] = []

    for log in logs:
        required = _TOOL_REQUIRED_KEYS.get(log.tool_name)
        if required and any(k not in log.input_payload for k in required):
            risk = HallucinationRisk.HIGH
            risk_factors.append(
                f"Missing required keys in payload for tool '{log.tool_name}'"
            )
            notes.append(
                f"Hallucination detected: Missing required keys in tool '{log.tool_name}'."
            )
            break

    # Elevate low → medium when the trajectory itself is suspicious.
    if risk == HallucinationRisk.LOW:
        if loop_detected:
            risk = HallucinationRisk.MEDIUM
            risk_factors.append("Loop detected during trajectory")
            notes.append("Hallucination Risk: Medium. A loop was triggered.")
        elif total_calls > 0 and success_rate < 0.5:
            risk = HallucinationRisk.MEDIUM
            risk_factors.append(f"Low tool success rate ({success_rate:.0%})")
            notes.append(
                f"Hallucination Risk: Medium. Low success rate ({success_rate:.0%})."
            )

    if risk == HallucinationRisk.LOW:
        risk_factors.append("All tool payloads structurally valid")
        notes.append("Hallucination Risk: Low. All tool inputs were structurally sound.")

    if loop_detected:
        notes.append("System Warning: Infinite loop logic was triggered during execution.")

    return EvaluationReport(
        task_completed=task_completed,
        efficiency_score=efficiency_score,
        loop_detected=loop_detected,
        hallucination_risk=risk,
        total_tool_calls=total_calls,
        persona_name=persona_name,
        latency_ms=latency_ms,
        notes=notes,
        success_rate=success_rate,
        risk_factors=risk_factors,
    )