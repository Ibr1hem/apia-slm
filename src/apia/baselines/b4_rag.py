"""B4: RAG-based procedural guidance baseline (always generates fresh plans via shared StructuredPlanner)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from apia.baselines.b3_semantic import _cosine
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


class B4RagGuidanceRunner:
    """Retrieves top-k prior procedural examples into prompt context for fresh plan generation."""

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
        context_budget_chars: int = 3200,
    ) -> None:
        self.cache_store = cache_store
        self.provider = provider
        self.executor = executor
        self.planner = planner
        self.embedding_model_tag = embedding_model_tag
        self.embedding_model_digest = embedding_model_digest
        self.semantic_threshold = semantic_threshold
        self.max_candidates = max_candidates
        self.context_budget_chars = context_budget_chars

    @staticmethod
    def _evt(events: list[dict[str, Any]], t0: float, name: str, **details: Any) -> None:
        events.append({"t_ms": round((time.perf_counter() - t0) * 1000.0, 3), "event": name, **details})

    def _format_guidance(self, ranked: list[tuple[float, dict[str, Any]]]) -> tuple[str | None, list[str], int]:
        if not ranked:
            return None, [], 0
        blocks: list[str] = []
        ids: list[str] = []
        used_chars = 0
        for score, ent in ranked:
            cols = [c.name for c in ent["artifact"].columns]
            snippet = (
                f"- Example {ent['entry_id']} (similarity={score:.3f}, kind={ent['artifact_kind']}, "
                f"cols={cols}):\n"
                f"  Instruction: {ent['instruction']}\n"
                f"  Verified Plan: {json.dumps(ent['plan'].model_dump(mode='json'), ensure_ascii=False)}"
            )
            if used_chars + len(snippet) > self.context_budget_chars and blocks:
                break
            blocks.append(snippet)
            ids.append(ent["entry_id"])
            used_chars += len(snippet) + 1
        text = "\n".join(blocks)
        est_tokens = max(1, len(text) // 3)
        return text, ids, est_tokens

    def run_task(self, request: TaskRequest, workspace_dir: Path, inf_config: InferenceConfig) -> BaselineTrace:
        t0 = time.perf_counter()
        events: list[dict[str, Any]] = []
        timings = StageTimings()
        self._evt(events, t0, "task_received", task_id=request.task_id, baseline="b4_rag_guidance")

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

        # Retrieve relevant prior examples via digest-aware semantic embeddings
        te0 = time.perf_counter()
        emb_resp = self.provider.embed(self.embedding_model_tag, request.instruction)
        timings.embed_ms = (time.perf_counter() - te0) * 1000.0
        emb_calls = 1
        emb_toks = emb_resp.input_tokens
        emb_tok_note = None if emb_toks is not None else "prompt_eval_count_unavailable_from_embed_api"

        ranked: list[tuple[float, dict[str, Any]]] = []
        if emb_resp.success and emb_resp.embedding:
            q_vec = np.asarray(emb_resp.embedding, dtype=float)
            digest = self.embedding_model_digest or emb_resp.model_digest or "unknown"
            cached_vecs, _ = self.cache_store.get_compatible_embeddings(
                model_tag=self.embedding_model_tag,
                model_digest=digest,
                expected_dim=int(q_vec.size),
                index_version=EMBEDDING_INDEX_VERSION,
            )
            ts0 = time.perf_counter()
            for ent in self.cache_store.list_all_entries():
                vec = cached_vecs.get(ent["entry_id"])
                if vec is None:
                    continue
                sc = _cosine(q_vec, np.asarray(vec, dtype=float))
                if sc >= self.semantic_threshold:
                    ranked.append((sc, ent))
            ranked.sort(key=lambda x: (-x[0], x[1]["entry_id"]))
            ranked = ranked[: self.max_candidates]
            timings.retrieve_sem_ms = (time.perf_counter() - ts0) * 1000.0

        guidance, ex_ids, rag_tok_est = self._format_guidance(ranked)
        self._evt(
            events,
            t0,
            "rag_examples_retrieved",
            count=len(ex_ids),
            example_ids=ex_ids,
            rag_tokens_est=rag_tok_est,
            embed_calls=emb_calls,
        )

        # Prompt length / context overflow pre-check (never silently truncate!)
        sys_p, usr_p = self.planner._build_prompts(request, guidance_context=guidance)
        est_prompt_tok = (len(sys_p) + len(usr_p)) // 3
        if est_prompt_tok + 256 > inf_config.num_ctx:
            msg = f"RAG prompt (~{est_prompt_tok} tokens) approaches/exceeds num_ctx={inf_config.num_ctx}"
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._evt(events, t0, "context_overflow_detected", est_tokens=est_prompt_tok)
            return BaselineTrace(
                outcome=ExecutionOutcome(
                    status=TerminalStatus.FAILED_VALIDATION,
                    failure_category=FailureCategory.CONTEXT_OVERFLOW,
                    error_message=msg,
                ),
                retrieval_route="b4_context_overflow",
                verification_outcome="context_overflow",
                retrieved_example_ids=ex_ids,
                rag_context_tokens_est=rag_tok_est,
                embedding_calls=emb_calls,
                embedding_input_tokens=emb_toks,
                embedding_tokens_note=emb_tok_note,
                timings=timings,
                events=events,
            )

        # Always generate fresh plan using retrieved procedural examples as guidance
        psum = self.planner.plan(request, inf_config, guidance_context=guidance)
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
        self._evt(events, t0, "rag_fresh_plan_executed", status=outcome.status.value)
        return BaselineTrace(
            outcome=outcome,
            plan=psum.plan,
            initial_plan=psum.initial_plan,
            initial_failure_category=psum.initial_failure_category,
            retrieval_route="b4_rag_guided_fresh_plan" if ex_ids else "b4_rag_no_examples_fresh_plan",
            verification_outcome="validator_passed" if psum.plan else "validation_failed",
            retrieved_example_ids=ex_ids,
            rag_context_tokens_est=rag_tok_est,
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
