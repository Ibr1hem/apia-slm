"""B3: Conventional Semantic Plan Cache baseline (strict & fallback; guarded & unguarded diagnostic)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from apia.baselines.b2_cache import _rebind_file_only
from apia.baselines.plan_cache_store import PlanCacheStore
from apia.baselines.types import BaselineTrace
from apia.contracts import (
    EMBEDDING_INDEX_VERSION,
    ExecutionOutcome,
    FailureCategory,
    InferenceConfig,
    StageTimings,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import InferenceProvider
from apia.planner import StructuredPlanner
from apia.understanding import TaskUnderstanding


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class B3SemanticCacheRunner:
    """Embedding-based concrete plan cache WITHOUT APIA operational-signature filtering or slot binding."""

    def __init__(
        self,
        cache_store: PlanCacheStore,
        provider: InferenceProvider,
        executor: DeterministicExecutor,
        planner: StructuredPlanner,
        embedding_model_tag: str,
        embedding_model_digest: str | None = None,
        semantic_threshold: float = 0.70,
        max_candidates: int = 3,
        allow_fallback: bool = True,
        unguarded: bool = False,
    ) -> None:
        self.cache_store = cache_store
        self.provider = provider
        self.executor = executor
        self.planner = planner
        self.embedding_model_tag = embedding_model_tag
        self.embedding_model_digest = embedding_model_digest
        self.semantic_threshold = semantic_threshold
        self.max_candidates = max_candidates
        self.allow_fallback = allow_fallback
        self.unguarded = unguarded

    @staticmethod
    def _evt(events: list[dict[str, Any]], t0: float, name: str, **details: Any) -> None:
        events.append({"t_ms": round((time.perf_counter() - t0) * 1000.0, 3), "event": name, **details})

    def run_task(self, request: TaskRequest, workspace_dir: Path, inf_config: InferenceConfig) -> BaselineTrace:
        t0 = time.perf_counter()
        events: list[dict[str, Any]] = []
        timings = StageTimings()
        lbl = ("b3_semantic_fallback" if self.allow_fallback else "b3_semantic_strict") + ("_unguarded" if self.unguarded else "")
        self._evt(events, t0, "task_received", task_id=request.task_id, baseline=lbl)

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

        # Compute query embedding directly (conventional semantic cache has no Stage-2 structural skip)
        te0 = time.perf_counter()
        emb_resp = self.provider.embed(self.embedding_model_tag, request.instruction)
        timings.embed_ms = (time.perf_counter() - te0) * 1000.0
        emb_calls = 1
        emb_toks = emb_resp.input_tokens
        emb_tok_note = None if emb_toks is not None else "prompt_eval_count_unavailable_from_embed_api"

        selected: tuple[float, dict[str, Any]] | None = None
        compat_reason: str | None = None
        if emb_resp.success and emb_resp.embedding:
            q_vec = np.asarray(emb_resp.embedding, dtype=float)
            digest = self.embedding_model_digest or emb_resp.model_digest or "unknown"
            cached_vecs, _warnings = self.cache_store.get_compatible_embeddings(
                model_tag=self.embedding_model_tag,
                model_digest=digest,
                expected_dim=int(q_vec.size),
                index_version=EMBEDDING_INDEX_VERSION,
            )
            ts0 = time.perf_counter()
            entries = self.cache_store.list_all_entries()
            scored: list[tuple[float, str, dict[str, Any]]] = []
            for ent in entries:
                vec = cached_vecs.get(ent["entry_id"])
                if vec is None:
                    continue
                sc = _cosine(q_vec, np.asarray(vec, dtype=float))
                if sc >= self.semantic_threshold:
                    scored.append((sc, ent["entry_id"], ent))
            scored.sort(key=lambda x: (-x[0], x[1]))
            timings.retrieve_sem_ms = (time.perf_counter() - ts0) * 1000.0
            if scored:
                selected = (round(scored[0][0], 6), scored[0][2])

        self._evt(
            events,
            t0,
            "semantic_cache_lookup",
            hit=selected is not None,
            entry_id=selected[1]["entry_id"] if selected else None,
            score=selected[0] if selected else None,
            embed_calls=emb_calls,
        )

        if selected is not None:
            sc_val, ent = selected
            rebound = _rebind_file_only(ent["plan"], request.artifact.filename)
            val = self.executor.validator.validate(rebound, request, check_alignment=not self.unguarded)
            if val.valid:
                tx0 = time.perf_counter()
                outcome = self.executor.execute(rebound, request, workspace_dir, check_alignment=not self.unguarded)
                timings.exec_ms = (time.perf_counter() - tx0) * 1000.0
                timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
                self._evt(events, t0, "semantic_cache_executed", entry_id=ent["entry_id"], status=outcome.status.value)
                return BaselineTrace(
                    outcome=outcome,
                    plan=rebound,
                    initial_plan=rebound,
                    retrieval_route="b3_semantic_hit_unguarded" if self.unguarded else "b3_semantic_hit",
                    verification_outcome="unguarded_executed" if self.unguarded else "validator_passed",
                    cache_hit=True,
                    retrieved_example_ids=[ent["entry_id"]],
                    compatibility_reason=f"semantic_score={sc_val}",
                    embedding_calls=emb_calls,
                    embedding_input_tokens=emb_toks,
                    embedding_tokens_note=emb_tok_note,
                    timings=timings,
                    events=events,
                )
            compat_reason = f"Semantic hit {ent['entry_id']} (score={sc_val}) failed validator: {val.message}"
            self._evt(events, t0, "semantic_cache_invalid", entry_id=ent["entry_id"], reason=val.message)

        if not self.allow_fallback:
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._evt(events, t0, "strict_cache_miss", reason=compat_reason or "semantic_miss")
            return BaselineTrace(
                outcome=ExecutionOutcome(
                    status=TerminalStatus.FAILED_CACHE_MISS,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE if selected else FailureCategory.CACHE_MISS,
                    error_message=compat_reason or "No semantic cache entry above threshold (B3-Strict)",
                ),
                retrieval_route="b3_semantic_strict_miss",
                verification_outcome="cache_miss",
                compatibility_reason=compat_reason,
                cache_hit=selected is not None,
                retrieved_example_ids=[selected[1]["entry_id"]] if selected else [],
                embedding_calls=emb_calls,
                embedding_input_tokens=emb_toks,
                embedding_tokens_note=emb_tok_note,
                timings=timings,
                events=events,
            )

        self._evt(events, t0, "fresh_planning_fallback", reason=compat_reason or "semantic_miss")
        psum = self.planner.plan(request, inf_config)
        timings.plan_ms = psum.initial_plan_ms
        timings.repair_ms = psum.repair_ms
        if psum.plan is not None:
            tx0 = time.perf_counter()
            outcome = self.executor.execute(psum.plan, request, workspace_dir)
            timings.exec_ms = (time.perf_counter() - tx0) * 1000.0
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
            retrieval_route="b3_fallback_fresh_plan",
            verification_outcome="fallback_planner_executed",
            compatibility_reason=compat_reason,
            fallback_triggered=True,
            cache_hit=selected is not None,
            retrieved_example_ids=[selected[1]["entry_id"]] if selected else [],
            planning_calls=psum.planning_calls,
            repair_calls=psum.repair_calls,
            embedding_calls=emb_calls,
            embedding_input_tokens=emb_toks,
            embedding_tokens_note=emb_tok_note,
            input_tokens_initial=psum.input_tokens_initial,
            output_tokens_initial=psum.output_tokens_initial,
            repair_input_tokens=psum.input_tokens_repair,
            repair_output_tokens=psum.output_tokens_repair,
            model_digest=psum.model_digest,
            unsupported_options=psum.unsupported_options,
            timings=timings,
            events=events,
        )
