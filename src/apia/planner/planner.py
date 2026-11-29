"""Shared structured generative planner with schema validation and bounded repair."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from apia.contracts import (
    ExecutionPlan,
    FailureCategory,
    InferenceConfig,
    InferenceRequest,
    InferenceResponse,
    TaskRequest,
    ToolDefinition,
    ValidationOutcome,
)
from apia.executor import PlanValidator
from apia.inference import InferenceProvider

PLAN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["execute", "clarify", "reject"]},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string"},
                    "args": {"type": "object"},
                },
                "required": ["tool", "args"],
                "additionalProperties": False,
            },
        },
        "reason": {"type": ["string", "null"]},
    },
    "required": ["action", "steps"],
    "additionalProperties": False,
}


@dataclass
class PlanningAttemptSummary:
    """Tracks initial planning vs. bounded repair calls, tokens, and timings separately."""

    initial_plan: ExecutionPlan | None = None
    initial_validation: ValidationOutcome | None = None
    initial_failure_category: FailureCategory = FailureCategory.NONE
    plan: ExecutionPlan | None = None
    validation: ValidationOutcome | None = None
    planning_calls: int = 0
    repair_calls: int = 0
    initial_plan_ms: float = 0.0
    repair_ms: float = 0.0
    input_tokens_initial: int | None = None
    output_tokens_initial: int | None = None
    input_tokens_repair: int | None = None
    output_tokens_repair: int | None = None
    model_digest: str | None = None
    unsupported_options: list[str] = field(default_factory=list)
    failure_category: FailureCategory = FailureCategory.NONE
    error_message: str | None = None
    raw_responses: list[str] = field(default_factory=list)

    @property
    def total_input_tokens(self) -> int | None:
        vals = [v for v in (self.input_tokens_initial, self.input_tokens_repair) if v is not None]
        return sum(vals) if vals else None

    @property
    def total_output_tokens(self) -> int | None:
        vals = [v for v in (self.output_tokens_initial, self.output_tokens_repair) if v is not None]
        return sum(vals) if vals else None


class StructuredPlanner:
    """Model-agnostic structured plan generator shared across all LLM-based baselines."""

    def __init__(
        self,
        provider: InferenceProvider,
        validator: PlanValidator,
        max_repairs: int = 1,
    ) -> None:
        self.provider = provider
        self.validator = validator
        self.max_repairs = max_repairs

    @staticmethod
    def _format_tool_catalog(tools: list[ToolDefinition]) -> str:
        compact = []
        for t in tools:
            compact.append(
                {
                    "tool": t.name,
                    "desc": t.description,
                    "in": [x.value for x in t.input_types],
                    "out": t.output_type.value,
                    "args": {
                        p.name: (
                            f"{p.param_type}{' (required)' if p.required else ' (optional)'}"
                            + (f" one of {p.allowed_values}" if p.allowed_values else "")
                        )
                        for p in t.parameters
                    },
                }
            )
        return json.dumps(compact, ensure_ascii=False)

    @staticmethod
    def _format_artifact_summary(request: TaskRequest) -> str:
        art = request.artifact
        summary: dict[str, Any] = {
            "filename": art.filename,
            "kind": art.kind.value,
            "size_bytes": art.size_bytes,
            "row_count": art.row_count,
            "line_count": art.line_count,
        }
        if art.columns:
            summary["columns"] = [{"name": c.name, "type": c.inferred_type} for c in art.columns]
        if art.json_top_keys:
            summary["json_top_keys"] = art.json_top_keys
        return json.dumps(summary, ensure_ascii=False)

    def _build_prompts(self, request: TaskRequest, guidance_context: str | None = None) -> tuple[str, str]:
        sys_prompt = (
            "You are a deterministic workflow planner. Output ONLY valid JSON matching the schema "
            '{"action": "execute"|"clarify"|"reject", "steps": [{"tool": str, "args": dict}], "reason": str|null}. '
            "Rules:\n"
            "1. For action='execute', steps MUST contain the COMPLETE end-to-end tool pipeline from reading "
            "the file through all filtering, sorting, aggregation, or formatting steps needed for the final output "
            "(never stop after just read_csv/read_json/read_text). Set reason=null when executing.\n"
            "2. Step 0 MUST be a source reader with file equal to artifact.filename.\n"
            "3. Each step's args must pass literal values only (e.g. {\"file\": \"sales.csv\"}, never pass 'rows'/'text' pipeline inputs or {\"type\":...} wrappers).\n"
            "4. Use action='clarify' with steps=[] if the request is ambiguous (missing target column, metric, or direction). "
            "Use action='reject' with steps=[] if a referenced column/path is absent in Artifact or requires unsupported operations. "
            "NEVER silently substitute a different existing column when a requested column or JSON path does not exist."
        )
        parts = [
            f"Task ID: {request.task_id}",
            f"Instruction: {request.instruction}",
            f"Artifact: {self._format_artifact_summary(request)}",
            f"Allowed Tools: {self._format_tool_catalog(self.validator.public_tools())}",
        ]
        if guidance_context:
            parts.append(f"Procedural Reference Guidance:\n{guidance_context}")
        return sys_prompt, "\n".join(parts)

    @staticmethod
    def parse_plan_json(raw_text: str) -> tuple[ExecutionPlan | None, FailureCategory, str]:
        text = raw_text.strip()
        if not text:
            return None, FailureCategory.INVALID_JSON, "Empty model response"
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end <= start:
                return None, FailureCategory.INVALID_JSON, "Response does not contain JSON object"
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError as exc:
                return None, FailureCategory.INVALID_JSON, f"Malformed JSON: {exc}"
        try:
            plan = ExecutionPlan.model_validate(data)
            return plan, FailureCategory.NONE, ""
        except ValidationError as exc:
            return None, FailureCategory.SCHEMA_VALIDATION_ERROR, str(exc)

    def plan(
        self,
        request: TaskRequest,
        config: InferenceConfig,
        guidance_context: str | None = None,
    ) -> PlanningAttemptSummary:
        summary = PlanningAttemptSummary()
        sys_prompt, user_prompt = self._build_prompts(request, guidance_context=guidance_context)

        t0 = time.perf_counter()
        resp: InferenceResponse = self.provider.generate(
            InferenceRequest(
                purpose="plan",
                config=config,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                json_schema=PLAN_JSON_SCHEMA,
            )
        )
        summary.initial_plan_ms = (time.perf_counter() - t0) * 1000.0
        summary.planning_calls = 1
        summary.model_digest = resp.model_digest
        summary.input_tokens_initial = resp.input_tokens
        summary.output_tokens_initial = resp.output_tokens
        summary.unsupported_options.extend(resp.unsupported_options)
        summary.raw_responses.append(resp.raw_text)

        if not resp.success:
            summary.initial_failure_category = resp.error_category
            summary.failure_category = resp.error_category
            summary.error_message = resp.error_message
            return summary

        plan, parse_err, parse_msg = self.parse_plan_json(resp.raw_text)
        summary.initial_plan = plan
        if plan is not None:
            val = self.validator.validate(plan, request)
            summary.initial_validation = val
            if val.valid:
                summary.plan = plan
                summary.validation = val
                return summary
            diag_cat, diag_msg = val.failure_category, val.message
        else:
            diag_cat, diag_msg = parse_err, parse_msg
            summary.initial_validation = ValidationOutcome(
                valid=False, failure_category=diag_cat, message=diag_msg
            )
        summary.initial_failure_category = diag_cat

        # Bounded repair if allowed
        if self.max_repairs <= 0:
            summary.failure_category = diag_cat
            summary.error_message = diag_msg
            summary.validation = summary.initial_validation
            return summary

        repair_prompt = (
            f"{user_prompt}\n\n"
            f"Previous output was invalid ({diag_cat.value}: {diag_msg}).\n"
            f"Previous raw output: {resp.raw_text}\n"
            "Return corrected JSON matching the schema."
        )
        rt0 = time.perf_counter()
        rep_resp = self.provider.generate(
            InferenceRequest(
                purpose="repair",
                config=config,
                system_prompt=sys_prompt,
                user_prompt=repair_prompt,
                json_schema=PLAN_JSON_SCHEMA,
            )
        )
        summary.repair_ms = (time.perf_counter() - rt0) * 1000.0
        summary.repair_calls = 1
        summary.input_tokens_repair = rep_resp.input_tokens
        summary.output_tokens_repair = rep_resp.output_tokens
        summary.unsupported_options.extend(
            opt for opt in rep_resp.unsupported_options if opt not in summary.unsupported_options
        )
        summary.raw_responses.append(rep_resp.raw_text)

        if not rep_resp.success:
            summary.failure_category = rep_resp.error_category
            summary.error_message = rep_resp.error_message
            return summary

        rep_plan, rep_err, rep_msg = self.parse_plan_json(rep_resp.raw_text)
        if rep_plan is None:
            summary.failure_category = rep_err
            summary.error_message = rep_msg
            summary.validation = ValidationOutcome(valid=False, failure_category=rep_err, message=rep_msg)
            return summary

        rep_val = self.validator.validate(rep_plan, request)
        summary.validation = rep_val
        if rep_val.valid:
            summary.plan = rep_plan
        else:
            summary.failure_category = rep_val.failure_category
            summary.error_message = rep_val.message
        return summary
