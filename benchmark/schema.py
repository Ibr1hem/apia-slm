"""Benchmark task schema with strict separation between public TaskRequest and hidden oracle."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from apia.contracts import TaskRequest
from apia.understanding import inspect_artifact


class OracleSpec(BaseModel):
    """Hidden ground-truth specification (never exposed to executing agents)."""

    model_config = ConfigDict(extra="forbid")

    operation: str
    params: dict[str, Any] = Field(default_factory=dict)
    expected_action: Literal["execute", "clarify", "reject"] = "execute"
    expected_output: Any = None
    expected_output_shape: Literal["mapping", "rows", "record", "list_str", "scalar", "none"] = "mapping"
    discriminative_alternatives: list[dict[str, Any]] = Field(default_factory=list)


class BenchmarkTask(BaseModel):
    """Full benchmark entry including hidden oracle fields."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    partition: Literal["acquisition", "qualification", "dev", "calibration", "eval_heldout"]
    domain: Literal["tabular", "numerical", "json", "text", "multistep"]
    task_family: str
    template_id: str
    complexity: Literal["single_step", "multi_step", "control"] = "single_step"
    task_category: Literal[
        "exact_recurrence",
        "parameter_generalization",
        "paraphrase",
        "structural_variation",
        "novel_supported",
        "incompatible_trap",
        "ambiguous_request",
        "invalid_unsupported",
        "edge_case",
    ]
    instruction: str
    fixture_relpath: str
    oracle: OracleSpec

    def to_public_task_request(self, fixtures_root: Path) -> TaskRequest:
        """Build a candidate-visible TaskRequest with all oracle/ground-truth stripped."""
        fixture_path = (fixtures_root / self.fixture_relpath).resolve()
        artifact = inspect_artifact(fixture_path.parent, fixture_path.name, artifact_id=self.task_id)
        return TaskRequest(
            task_id=self.task_id,
            instruction=self.instruction,
            artifact=artifact,
        )
