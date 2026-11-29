"""Shared deterministic plan validator and bounded pipeline executor."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from apia.contracts import (
    DataEnvelope,
    DataEnvelopeType,
    ExecutionOutcome,
    ExecutionPlan,
    ExecutionStepTrace,
    FailureCategory,
    TaskRequest,
    TerminalStatus,
    ToolDefinition,
    ValidationOutcome,
)
from apia.executor.tools import (
    DEFAULT_MAX_INPUT_BYTES,
    DEFAULT_MAX_OUTPUT_BYTES,
    RegisteredTool,
    ToolExecutionError,
    build_default_registry,
)
from apia.understanding import TaskUnderstanding


class PlanValidator:
    """Validates bounded linear plans against tool definitions and TaskRequest."""

    def __init__(
        self,
        registry: dict[str, RegisteredTool] | None = None,
        max_steps: int = 12,
        enforce_semantic_alignment: bool = True,
    ) -> None:
        self.registry = registry or build_default_registry()
        self.max_steps = max_steps
        self.enforce_semantic_alignment = enforce_semantic_alignment

    def public_tools(self) -> list[ToolDefinition]:
        return [item.definition for item in self.registry.values()]

    def validate(
        self,
        plan: ExecutionPlan,
        request: TaskRequest,
        check_alignment: bool | None = None,
    ) -> ValidationOutcome:
        if plan.action in {"clarify", "reject"}:
            if plan.steps:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SCHEMA_VALIDATION_ERROR,
                    message=f"Plan action {plan.action!r} must not carry execution steps",
                )
            return ValidationOutcome(valid=True)

        if not plan.steps:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SCHEMA_VALIDATION_ERROR,
                message="Execute plan must contain at least one step",
            )
        if len(plan.steps) > self.max_steps:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.PLAN_LENGTH_EXCEEDED,
                message=f"Plan has {len(plan.steps)} steps; max allowed is {self.max_steps}",
            )

        current_type: DataEnvelopeType | None = None
        for idx, step in enumerate(plan.steps):
            reg = self.registry.get(step.tool)
            if reg is None:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.UNKNOWN_TOOL,
                    message=f"Unknown tool {step.tool!r}",
                    step_index=idx,
                )
            defn = reg.definition
            if idx == 0:
                if not defn.is_source_reader:
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.TYPE_MISMATCH,
                        message=f"Step 0 must be a source reader, got {step.tool!r}",
                        step_index=idx,
                    )
            else:
                if defn.is_source_reader:
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.TYPE_MISMATCH,
                        message=f"Source reader {step.tool!r} is only allowed at step 0",
                        step_index=idx,
                    )
                if current_type not in defn.input_types and not (
                    step.tool in {"extract_json_path", "json_to_rows"}
                    and current_type in {DataEnvelopeType.JSON_OBJ, DataEnvelopeType.MAPPING}
                ):
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.TYPE_MISMATCH,
                        message=f"Step {idx} ({step.tool}) does not accept {current_type}",
                        step_index=idx,
                    )

            arg_err = self._validate_args(defn, step.args, request)
            if arg_err is not None:
                return ValidationOutcome(
                    valid=False,
                    failure_category=arg_err[0],
                    message=arg_err[1],
                    step_index=idx,
                )
            current_type = defn.output_type

        do_align = self.enforce_semantic_alignment if check_alignment is None else check_alignment
        if do_align:
            align = TaskUnderstanding.check_plan_alignment(plan, request, registry=self.registry)
            if not align.valid:
                return align

        return ValidationOutcome(valid=True)

    @staticmethod
    def _validate_args(
        defn: ToolDefinition, args: dict[str, Any], request: TaskRequest
    ) -> tuple[FailureCategory, str] | None:
        param_map = {p.name: p for p in defn.parameters}
        unknown_keys = set(args.keys()) - set(param_map.keys())
        if unknown_keys:
            return (
                FailureCategory.INVALID_TOOL_ARGS,
                f"Unexpected arguments for {defn.name}: {sorted(unknown_keys)}",
            )

        for spec in defn.parameters:
            if spec.required and spec.name not in args:
                return (
                    FailureCategory.INVALID_TOOL_ARGS,
                    f"Missing required argument {spec.name!r} for {defn.name}",
                )
            if spec.name not in args:
                continue
            val = args[spec.name]
            if spec.param_type == "boolean" and not isinstance(val, bool):
                return FailureCategory.INVALID_TOOL_ARGS, f"{spec.name} must be boolean"
            if spec.param_type == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
                return FailureCategory.INVALID_TOOL_ARGS, f"{spec.name} must be integer"
            if spec.param_type == "string_list" and (
                not isinstance(val, list) or not val or not all(isinstance(x, str) for x in val)
            ):
                return FailureCategory.INVALID_TOOL_ARGS, f"{spec.name} must be a non-empty list of strings"
            if spec.param_type == "enum" and spec.allowed_values and str(val) not in spec.allowed_values:
                return (
                    FailureCategory.INVALID_TOOL_ARGS,
                    f"{spec.name}={val!r} not in {spec.allowed_values}",
                )

        if defn.is_source_reader:
            file_arg = str(args.get("file", ""))
            if file_arg != request.artifact.filename:
                return (
                    FailureCategory.WORKSPACE_VIOLATION,
                    f"Source file {file_arg!r} does not match task artifact {request.artifact.filename!r}",
                )
        return None


class DeterministicExecutor:
    """Shared bounded linear executor with workspace isolation and cooperative timeout/cancellation."""

    def __init__(
        self,
        registry: dict[str, RegisteredTool] | None = None,
        max_steps: int = 12,
        max_input_bytes: int = DEFAULT_MAX_INPUT_BYTES,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        execution_timeout_s: float = 15.0,
    ) -> None:
        self.registry = registry or build_default_registry()
        self.validator = PlanValidator(self.registry, max_steps=max_steps)
        self.max_input_bytes = max_input_bytes
        self.max_output_bytes = max_output_bytes
        self.execution_timeout_s = execution_timeout_s

    def execute(
        self,
        plan: ExecutionPlan,
        request: TaskRequest,
        workspace_dir: Path,
        cancel_event: threading.Event | None = None,
        check_alignment: bool | None = None,
    ) -> ExecutionOutcome:
        t_start = time.perf_counter()

        if plan.action == "clarify":
            return ExecutionOutcome(
                status=TerminalStatus.CLARIFIED,
                failure_category=FailureCategory.AMBIGUOUS_REQUEST,
                error_message=plan.reason or "Request requires clarification",
                total_exec_ms=(time.perf_counter() - t_start) * 1000.0,
            )
        if plan.action == "reject":
            return ExecutionOutcome(
                status=TerminalStatus.REJECTED_APPROPRIATELY,
                failure_category=FailureCategory.UNSUPPORTED_OPERATION,
                error_message=plan.reason or "Request unsupported or invalid",
                total_exec_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        val = self.validator.validate(plan, request, check_alignment=check_alignment)
        if not val.valid:
            return ExecutionOutcome(
                status=TerminalStatus.FAILED_VALIDATION,
                failure_category=val.failure_category,
                error_message=val.message,
                total_exec_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        envelope: DataEnvelope | None = None
        traces: list[ExecutionStepTrace] = []

        for idx, step in enumerate(plan.steps):
            if cancel_event is not None and cancel_event.is_set():
                return ExecutionOutcome(
                    status=TerminalStatus.CANCELLED,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    error_message="Execution cancelled cooperatively before step",
                    step_traces=traces,
                    total_exec_ms=(time.perf_counter() - t_start) * 1000.0,
                )
            if (time.perf_counter() - t_start) > self.execution_timeout_s:
                return ExecutionOutcome(
                    status=TerminalStatus.TIMEOUT,
                    failure_category=FailureCategory.EXECUTION_TIMEOUT,
                    error_message=f"Cooperative timeout exceeded ({self.execution_timeout_s}s) before step {idx}",
                    step_traces=traces,
                    total_exec_ms=(time.perf_counter() - t_start) * 1000.0,
                )

            reg = self.registry[step.tool]
            in_type = envelope.envelope_type if envelope is not None else None
            step_t0 = time.perf_counter()
            try:
                envelope = reg.handler(envelope, step.args, workspace_dir, self.max_input_bytes)
                step_ms = (time.perf_counter() - step_t0) * 1000.0
                traces.append(
                    ExecutionStepTrace(
                        step_index=idx,
                        tool=step.tool,
                        args=dict(step.args),
                        input_type=in_type,
                        output_type=envelope.envelope_type,
                        duration_ms=step_ms,
                        status="ok",
                    )
                )
            except ToolExecutionError as exc:
                step_ms = (time.perf_counter() - step_t0) * 1000.0
                traces.append(
                    ExecutionStepTrace(
                        step_index=idx,
                        tool=step.tool,
                        args=dict(step.args),
                        input_type=in_type,
                        output_type=None,
                        duration_ms=step_ms,
                        status="error",
                        error_code=exc.category,
                        error_message=exc.message,
                    )
                )
                return ExecutionOutcome(
                    status=TerminalStatus.FAILED_EXECUTION,
                    failure_category=exc.category,
                    error_message=exc.message,
                    step_traces=traces,
                    total_exec_ms=(time.perf_counter() - t_start) * 1000.0,
                )

        assert envelope is not None
        serialized = json.dumps(envelope.payload, ensure_ascii=False)
        out_bytes = len(serialized.encode("utf-8"))
        if out_bytes > self.max_output_bytes:
            return ExecutionOutcome(
                status=TerminalStatus.FAILED_EXECUTION,
                failure_category=FailureCategory.OUTPUT_LIMIT_EXCEEDED,
                error_message=f"Output payload {out_bytes} bytes exceeds limit {self.max_output_bytes}",
                step_traces=traces,
                total_exec_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        return ExecutionOutcome(
            status=TerminalStatus.COMPLETED,
            output_type=envelope.envelope_type,
            output_payload=envelope.payload,
            step_traces=traces,
            total_exec_ms=(time.perf_counter() - t_start) * 1000.0,
        )
