"""Shared baseline trace dataclass used by B0, B2, B3, and B4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apia.contracts import (
    ExecutionOutcome,
    ExecutionPlan,
    FailureCategory,
    StageTimings,
)


@dataclass
class BaselineTrace:
    """Unified execution and cost accounting bundle returned by B0, B2, B3, and B4 runners."""

    outcome: ExecutionOutcome
    plan: ExecutionPlan | None = None
    initial_plan: ExecutionPlan | None = None
    initial_failure_category: FailureCategory = FailureCategory.NONE
    retrieval_route: str = "none"
    verification_outcome: str = "not_applicable"
    compatibility_reason: str | None = None
    fallback_triggered: bool = False
    cache_hit: bool | None = None
    retrieved_example_ids: list[str] = field(default_factory=list)
    rag_context_tokens_est: int | None = None
    planning_calls: int = 0
    repair_calls: int = 0
    embedding_calls: int = 0
    embedding_input_tokens: int | None = None
    embedding_tokens_note: str | None = None
    input_tokens_initial: int | None = None
    output_tokens_initial: int | None = None
    repair_input_tokens: int | None = None
    repair_output_tokens: int | None = None
    model_digest: str | None = None
    unsupported_options: list[str] = field(default_factory=list)
    timings: StageTimings = field(default_factory=StageTimings)
    events: list[dict[str, Any]] = field(default_factory=list)
