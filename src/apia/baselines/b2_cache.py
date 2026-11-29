"""B2: Conventional Exact Plan Cache baseline (strict & fallback-enabled)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from apia.baselines.plan_cache_store import PlanCacheStore
from apia.baselines.types import BaselineTrace
from apia.contracts import (
    ExecutionOutcome,
    ExecutionPlan,
    FailureCategory,
    InferenceConfig,
    PlanStep,
    StageTimings,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.planner import StructuredPlanner
from apia.understanding import TaskUnderstanding


def _rebind_file_only(plan: ExecutionPlan, new_filename: str) -> ExecutionPlan:
    """Permit ONLY step-0 artifact filename update while preserving exact cached structure."""
    steps = []
    for idx, st in enumerate(plan.steps):
        args = dict(st.args)
        if idx == 0 and "file" in args:
            args["file"] = new_filename
        steps.append(PlanStep(tool=st.tool, args=args))
    return ExecutionPlan(action=plan.action, steps=steps, reason=plan.reason)


class B2ExactCacheRunner:
    """Normalized exact instruction cache (0 semantic retrieval, 0 generalized SkillIR)."""

    def __init__(
        self,
        cache_store: PlanCacheStore,
        executor: DeterministicExecutor,
        planner: StructuredPlanner,
        allow_fallback: bool = True,
    ) -> None:
        self.cache_store = cache_store
        self.executor = executor
        self.planner = planner
        self.allow_fallback = allow_fallback

    @staticmethod
    def _evt(events: list[dict[str, Any]], t0: float, name: str, **details: Any) -> None:
        events.append({"t_ms": round((time.perf_counter() - t0) * 1000.0, 3), "event": name, **details})

    def run_task(self, request: TaskRequest, workspace_dir: Path, inf_config: InferenceConfig) -> BaselineTrace:
        t0 = time.perf_counter()
        events: list[dict[str, Any]] = []
        timings = StageTimings()
        mode_lbl = "b2_exact_fallback" if self.allow_fallback else "b2_exact_strict"
        self._evt(events, t0, "task_received", task_id=request.task_id, baseline=mode_lbl)

        u0 = time.perf_counter()
        tu = TaskUnderstanding.analyze(request)
        timings.understand_ms = (time.perf_counter() - u0) * 1000.0
        self._evt(events, t0, "metadata_inspected", valid=tu.valid_for_execution)

        if not tu.valid_for_execution:
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._evt(events, t0, "rejected_precheck", reason=tu.reason)
            return BaselineTrace(
                outcome=ExecutionOutcome(
                    status=TerminalStatus.REJECTED_APPROPRIATELY,
                    failure_category=tu.failure_category,
                    error_message=tu.reason,
                ),
                retrieval_route="precheck_rejected",
                verification_outcome="rejected_precheck",
                compatibility_reason=tu.reason,
                timings=timings,
                events=events,
            )

        tr0 = time.perf_counter()
        hits = self.cache_store.lookup_exact(
            request.instruction,
            request.artifact.kind,
            artifact_filename=request.artifact.filename,
        )
        timings.retrieve_exact_ms = (time.perf_counter() - tr0) * 1000.0
        self._evt(events, t0, "exact_cache_lookup", hit=bool(hits), hit_count=len(hits))

        compat_reason: str | None = None
        if hits:
            hit = hits[0]
            rebound = _rebind_file_only(hit["plan"], request.artifact.filename)
            val = self.executor.validator.validate(rebound, request, check_alignment=True)
            if val.valid:
                te0 = time.perf_counter()
                outcome = self.executor.execute(rebound, request, workspace_dir)
                timings.exec_ms = (time.perf_counter() - te0) * 1000.0
                timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
                self._evt(events, t0, "exact_cache_executed", entry_id=hit["entry_id"], status=outcome.status.value)
                return BaselineTrace(
                    outcome=outcome,
                    plan=rebound,
                    initial_plan=rebound,
                    retrieval_route="b2_exact_hit",
                    verification_outcome="validator_passed",
                    cache_hit=True,
                    retrieved_example_ids=[hit["entry_id"]],
                    timings=timings,
                    events=events,
                )
            compat_reason = f"Exact cache entry {hit['entry_id']} incompatible: {val.message}"
            self._evt(events, t0, "exact_cache_incompatible", entry_id=hit["entry_id"], reason=val.message)

        if not self.allow_fallback:
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._evt(events, t0, "strict_cache_miss", reason=compat_reason or "exact_miss")
            return BaselineTrace(
                outcome=ExecutionOutcome(
                    status=TerminalStatus.FAILED_CACHE_MISS,
                    failure_category=FailureCategory.CACHE_MISS,
                    error_message=compat_reason or "No exact cache match found (B2-Strict)",
                ),
                retrieval_route="b2_exact_strict_miss",
                verification_outcome="cache_miss",
                compatibility_reason=compat_reason,
                cache_hit=bool(hits),
                retrieved_example_ids=[hits[0]["entry_id"]] if hits else [],
                timings=timings,
                events=events,
            )

        self._evt(events, t0, "fresh_planning_fallback", reason=compat_reason or "exact_miss")
        psum = self.planner.plan(request, inf_config)
        timings.plan_ms = psum.initial_plan_ms
        timings.repair_ms = psum.repair_ms
        if psum.plan is not None:
            te0 = time.perf_counter()
            outcome = self.executor.execute(psum.plan, request, workspace_dir)
            timings.exec_ms = (time.perf_counter() - te0) * 1000.0
        else:
            outcome = ExecutionOutcome(
                status=TerminalStatus.FAILED_VALIDATION,
                failure_category=psum.failure_category,
                error_message=psum.error_message,
            )
        timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
        self._evt(events, t0, "fallback_execution", status=outcome.status.value)
        return BaselineTrace(
            outcome=outcome,
            plan=psum.plan,
            initial_plan=psum.initial_plan,
            initial_failure_category=psum.initial_failure_category,
            retrieval_route="b2_fallback_fresh_plan",
            verification_outcome="fallback_planner_executed",
            compatibility_reason=compat_reason,
            fallback_triggered=True,
            cache_hit=bool(hits),
            retrieved_example_ids=[hits[0]["entry_id"]] if hits else [],
            planning_calls=psum.planning_calls,
            repair_calls=psum.repair_calls,
            input_tokens_initial=psum.input_tokens_initial,
            output_tokens_initial=psum.output_tokens_initial,
            repair_input_tokens=psum.input_tokens_repair,
            repair_output_tokens=psum.output_tokens_repair,
            model_digest=psum.model_digest,
            unsupported_options=psum.unsupported_options,
            timings=timings,
            events=events,
        )
