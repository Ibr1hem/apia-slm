"""APIA-SLM (B6) procedural execution, reuse, fallback, and acquisition orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apia.acquisition import SkillSynthesizer, instantiate_skill_plan
from apia.binding import ParameterBinder
from apia.contracts import (
    BindingMode,
    ExecutionOutcome,
    ExecutionPlan,
    ExecutionRegime,
    FailureCategory,
    InferenceConfig,
    SkillBankOrigin,
    SkillIR,
    SkillStatus,
    StageTimings,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import InferenceProvider
from apia.memory import ProceduralMemoryStore
from apia.planner import StructuredPlanner
from apia.retrieval import HierarchicalRetriever
from apia.understanding import TaskUnderstanding
from apia.verification import (
    CompatibilityVerifier,
    RuntimePostconditionChecker,
    SkillVerifier,
)


@dataclass
class ApiaExecutionTrace:
    """Complete architectural trace and resource/call breakdown for a single B6 attempt."""

    outcome: ExecutionOutcome
    plan: ExecutionPlan | None = None
    initial_plan: ExecutionPlan | None = None
    initial_failure_category: FailureCategory = FailureCategory.NONE
    selected_skill_id: str | None = None
    selected_skill_version: int | None = None
    retrieval_route: str = "miss"
    binding_method: str = "none"
    bound_parameters: dict[str, Any] = field(default_factory=dict)
    verification_outcome: str = "not_applicable"
    compatibility_state: str = "not_applicable"
    compatibility_reason: str | None = None
    fallback_triggered: bool = False
    planning_calls: int = 0
    repair_calls: int = 0
    embedding_calls: int = 0
    binding_calls: int = 0
    acquisition_calls: int = 0
    input_tokens_initial: int | None = None
    output_tokens_initial: int | None = None
    repair_input_tokens: int | None = None
    repair_output_tokens: int | None = None
    binding_input_tokens: int | None = None
    binding_output_tokens: int | None = None
    embedding_input_tokens: int | None = None
    embedding_tokens_note: str | None = None
    model_digest: str | None = None
    unsupported_options: list[str] = field(default_factory=list)
    timings: StageTimings = field(default_factory=StageTimings)
    events: list[dict[str, Any]] = field(default_factory=list)
    acquired_skill_id: str | None = None
    acquired_skill_status: str | None = None


class ApiaProceduralEngine:
    """Full Phase 4 APIA-SLM procedural architecture sharing executor and planner."""

    def __init__(
        self,
        memory: ProceduralMemoryStore,
        provider: InferenceProvider,
        executor: DeterministicExecutor,
        planner: StructuredPlanner,
        embedding_model_tag: str | None = None,
        embedding_model_digest: str | None = None,
        semantic_threshold: float = 0.70,
        max_retrieval_candidates: int = 3,
        binding_mode: BindingMode = BindingMode.DETERMINISTIC,
        regime: ExecutionRegime = ExecutionRegime.FROZEN_MEMORY,
        skill_bank_origin: SkillBankOrigin = SkillBankOrigin.NATIVE,
        allow_fallback_on_reuse_failure: bool = True,
        disable_semantic: bool = False,
        enable_exact_lookup: bool = True,
        enable_parameter_generalization: bool = True,
        enable_operational_compatibility: bool = True,
        enable_acquisition_verification: bool = True,
    ) -> None:
        self.memory = memory
        self.provider = provider
        self.executor = executor
        self.planner = planner
        self.embedding_model_tag = None if disable_semantic else embedding_model_tag
        self.embedding_model_digest = None if disable_semantic else embedding_model_digest
        self.binding_mode = binding_mode
        self.regime = regime
        self.skill_bank_origin = skill_bank_origin
        self.allow_fallback_on_reuse_failure = allow_fallback_on_reuse_failure
        self.disable_semantic = disable_semantic
        self.enable_exact_lookup = enable_exact_lookup
        self.enable_parameter_generalization = enable_parameter_generalization
        self.enable_operational_compatibility = enable_operational_compatibility
        self.enable_acquisition_verification = enable_acquisition_verification

        self.compat = CompatibilityVerifier(executor.validator)
        self.retriever = HierarchicalRetriever(
            memory=memory,
            compat=self.compat,
            provider=provider,
            embedding_model_tag=self.embedding_model_tag,
            embedding_model_digest=self.embedding_model_digest,
            semantic_threshold=semantic_threshold,
            max_candidates=max_retrieval_candidates,
            disable_semantic=disable_semantic,
            enable_exact_lookup=enable_exact_lookup,
            enable_parameter_generalization=enable_parameter_generalization,
        )
        self.binder = ParameterBinder(provider=provider, compat=self.compat)
        self.synthesizer = SkillSynthesizer(executor.validator)
        self.verifier = SkillVerifier(executor)

    @staticmethod
    def _event(events: list[dict[str, Any]], t_origin: float, name: str, **details: Any) -> None:
        events.append(
            {
                "t_ms": round((time.perf_counter() - t_origin) * 1000.0, 3),
                "event": name,
                **details,
            }
        )

    def run_task(
        self,
        request: TaskRequest,
        workspace_dir: Path,
        inf_config: InferenceConfig,
        run_id: str | None = None,
    ) -> ApiaExecutionTrace:
        t0 = time.perf_counter()
        events: list[dict[str, Any]] = []
        timings = StageTimings()
        self._event(
            events,
            t0,
            "task_received",
            task_id=request.task_id,
            exact_lookup=self.enable_exact_lookup,
            semantic=not self.disable_semantic,
            param_gen=self.enable_parameter_generalization,
            compat_guard=self.enable_operational_compatibility,
            acq_verify=self.enable_acquisition_verification,
            binding_mode=self.binding_mode.value,
        )

        # 1. Shared objective TaskUnderstanding pre-check
        tu0 = time.perf_counter()
        tu = TaskUnderstanding.analyze(request)
        timings.understand_ms = (time.perf_counter() - tu0) * 1000.0
        self._event(events, t0, "metadata_inspected", valid=tu.valid_for_execution, action=tu.recommended_action)

        if not tu.valid_for_execution:
            outcome = ExecutionOutcome(
                status=TerminalStatus.REJECTED_APPROPRIATELY,
                failure_category=tu.failure_category,
                error_message=tu.reason,
            )
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._event(events, t0, "rejected_precheck", reason=tu.reason)
            return ApiaExecutionTrace(
                outcome=outcome,
                retrieval_route="precheck_rejected",
                verification_outcome="rejected_precheck",
                compatibility_reason=tu.reason,
                timings=timings,
                events=events,
            )

        # 2. Hierarchical retrieval
        ret_trace = self.retriever.retrieve(request)
        timings.retrieve_exact_ms = ret_trace.exact_ms
        timings.retrieve_struct_ms = ret_trace.struct_ms
        timings.embed_ms = ret_trace.embed_ms
        timings.retrieve_sem_ms = ret_trace.sem_ms
        self._event(
            events,
            t0,
            "retrieval_completed",
            route=ret_trace.route_taken,
            candidates=len(ret_trace.candidates),
            embed_calls=ret_trace.embedding_calls,
            embed_skipped=ret_trace.embedding_skipped_reason,
        )

        bind_calls = 0
        bind_in_toks: list[int] = []
        bind_out_toks: list[int] = []
        last_compat_reason: str | None = None
        last_compat_state: str = "not_applicable"

        # 3. Bounded candidate binding + compatibility + direct execution
        for cand in ret_trace.candidates:
            sk = cand.skill
            tb0 = time.perf_counter()
            bind_res, bound_val = self.binder.bind_and_verify(
                request=request,
                skill=sk,
                mode=self.binding_mode,
                slm_config=inf_config,
                skip_operational_compat=not self.enable_operational_compatibility,
            )
            timings.bind_ms += (time.perf_counter() - tb0) * 1000.0
            bind_calls += bind_res.inference_calls
            if bind_res.input_tokens is not None:
                bind_in_toks.append(bind_res.input_tokens)
            if bind_res.output_tokens is not None:
                bind_out_toks.append(bind_res.output_tokens)

            if not bind_res.success or bound_val is None or not bound_val.valid:
                reason = bound_val.message if (bound_val is not None and not bound_val.valid) else bind_res.reason
                last_compat_reason = reason
                last_compat_state = bind_res.compatibility_state
                self._event(
                    events,
                    t0,
                    "compatibility_rejected",
                    skill_id=sk.skill_id,
                    state=bind_res.compatibility_state,
                    reason=reason,
                )
                continue

            # Candidate passed binding & full CompatibilityVerifier -> direct execution!
            self._event(events, t0, "skill_selected", skill_id=sk.skill_id, version=sk.version, stage=cand.stage)
            plan = instantiate_skill_plan(sk, bind_res.bound_params)
            te0 = time.perf_counter()
            outcome = self.executor.execute(plan, request, workspace_dir)
            timings.exec_ms = (time.perf_counter() - te0) * 1000.0
            self._event(events, t0, "direct_execution", status=outcome.status.value)

            # Runtime postcondition validation
            tv0 = time.perf_counter()
            post_val = (
                RuntimePostconditionChecker.validate(sk, outcome.output_type, outcome.output_payload)
                if outcome.status == TerminalStatus.COMPLETED
                else None
            )
            timings.verify_ms = (time.perf_counter() - tv0) * 1000.0

            post_ok = outcome.status == TerminalStatus.COMPLETED and post_val is not None and post_val.valid
            self._event(events, t0, "postcondition_validation", passed=post_ok)

            if post_ok:
                if self.regime == ExecutionRegime.ONLINE_ACQUISITION and not self.memory.frozen:
                    self.memory.record_usage(sk.skill_id, sk.version, success=True)
                timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
                emb_note = (
                    "disabled_by_mode"
                    if ret_trace.embedding_calls == 0
                    else (None if ret_trace.embedding_input_tokens is not None else "prompt_eval_count_unavailable_from_embed_api")
                )
                return ApiaExecutionTrace(
                    outcome=outcome,
                    plan=plan,
                    initial_plan=plan,
                    selected_skill_id=sk.skill_id,
                    selected_skill_version=sk.version,
                    retrieval_route=f"reused_{cand.stage}",
                    binding_method=bind_res.method.value,
                    bound_parameters=bind_res.bound_params,
                    verification_outcome="runtime_postconditions_passed",
                    compatibility_state=bind_res.compatibility_state,
                    embedding_calls=ret_trace.embedding_calls,
                    embedding_input_tokens=ret_trace.embedding_input_tokens,
                    embedding_tokens_note=emb_note,
                    binding_calls=bind_calls,
                    binding_input_tokens=sum(bind_in_toks) if bind_in_toks else None,
                    binding_output_tokens=sum(bind_out_toks) if bind_out_toks else None,
                    timings=timings,
                    events=events,
                )

            # Runtime reuse failure -> quarantine ONLY if mutable Online mode!
            fail_reason = (
                post_val.message if (post_val is not None and not post_val.valid) else (outcome.error_message or "execution_failed")
            )
            if self.regime == ExecutionRegime.ONLINE_ACQUISITION and not self.memory.frozen:
                new_st = self.memory.record_usage(sk.skill_id, sk.version, success=False, strike_quarantine_limit=1)
                if new_st == SkillStatus.QUARANTINED:
                    self._event(events, t0, "skill_quarantined", skill_id=sk.skill_id, version=sk.version, reason=fail_reason)

            if not self.allow_fallback_on_reuse_failure:
                timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
                fail_out = ExecutionOutcome(
                    status=TerminalStatus.FAILED_EXECUTION,
                    failure_category=post_val.failure_category if (post_val and not post_val.valid) else outcome.failure_category,
                    error_message=fail_reason,
                    step_traces=outcome.step_traces,
                    total_exec_ms=outcome.total_exec_ms,
                )
                return ApiaExecutionTrace(
                    outcome=fail_out,
                    plan=plan,
                    selected_skill_id=sk.skill_id,
                    selected_skill_version=sk.version,
                    retrieval_route=f"reuse_failed_{cand.stage}",
                    binding_method=bind_res.method.value,
                    bound_parameters=bind_res.bound_params,
                    verification_outcome=f"runtime_failed:{fail_reason}",
                    embedding_calls=ret_trace.embedding_calls,
                    binding_calls=bind_calls,
                    binding_input_tokens=sum(bind_in_toks) if bind_in_toks else None,
                    binding_output_tokens=sum(bind_out_toks) if bind_out_toks else None,
                    timings=timings,
                    events=events,
                )
            last_compat_reason = f"runtime_reuse_failed:{fail_reason}"
            break

        # 4. Fresh-planning fallback
        self._event(events, t0, "fresh_planning_fallback", reason=last_compat_reason or ret_trace.route_taken)
        plan_sum = self.planner.plan(request, inf_config)
        timings.plan_ms = plan_sum.initial_plan_ms
        timings.repair_ms = plan_sum.repair_ms

        if plan_sum.plan is None:
            st = (
                TerminalStatus.TIMEOUT
                if plan_sum.failure_category == FailureCategory.MODEL_TIMEOUT
                else (
                    TerminalStatus.FAILED_INFERENCE
                    if plan_sum.failure_category in {FailureCategory.MODEL_UNAVAILABLE, FailureCategory.UNSUPPORTED_OPTION}
                    else TerminalStatus.FAILED_VALIDATION
                )
            )
            outcome = ExecutionOutcome(
                status=st,
                failure_category=plan_sum.failure_category,
                error_message=plan_sum.error_message,
            )
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            emb_tok_note = (
                "disabled_by_mode"
                if ret_trace.embedding_calls == 0
                else (None if not ret_trace.embedding_tokens_missing else "prompt_eval_count_unavailable_from_embed_api")
            )
            return ApiaExecutionTrace(
                outcome=outcome,
                initial_plan=plan_sum.initial_plan,
                initial_failure_category=plan_sum.initial_failure_category,
                retrieval_route="fallback_planning_failed",
                binding_method=self.binding_mode.value if ret_trace.candidates else "none",
                compatibility_reason=last_compat_reason,
                fallback_triggered=True,
                planning_calls=plan_sum.planning_calls,
                repair_calls=plan_sum.repair_calls,
                embedding_calls=ret_trace.embedding_calls,
                embedding_input_tokens=(
                    None if ret_trace.embedding_tokens_missing else ret_trace.embedding_input_tokens
                ),
                embedding_tokens_note=emb_tok_note,
                binding_calls=bind_calls,
                input_tokens_initial=plan_sum.input_tokens_initial,
                output_tokens_initial=plan_sum.output_tokens_initial,
                repair_input_tokens=plan_sum.input_tokens_repair,
                repair_output_tokens=plan_sum.output_tokens_repair,
                binding_input_tokens=sum(bind_in_toks) if bind_in_toks else None,
                binding_output_tokens=sum(bind_out_toks) if bind_out_toks else None,
                model_digest=plan_sum.model_digest,
                unsupported_options=plan_sum.unsupported_options,
                timings=timings,
                events=events,
            )

        te1 = time.perf_counter()
        outcome = self.executor.execute(plan_sum.plan, request, workspace_dir)
        timings.exec_ms += (time.perf_counter() - te1) * 1000.0
        self._event(events, t0, "fallback_execution", status=outcome.status.value)

        acq_skill_id: str | None = None
        acq_skill_status: str | None = None
        acq_calls = 0
        acq_emb_toks: int | None = None

        # 5. Online Acquisition (ONLY in Online Regime and NEVER on frozen memory)
        if (
            self.regime == ExecutionRegime.ONLINE_ACQUISITION
            and not self.memory.frozen
            and outcome.status == TerminalStatus.COMPLETED
        ):
            acq_skill_id, acq_skill_status, acq_calls, acq_ms, acq_emb_toks = self._attempt_acquisition(
                request=request,
                plan=plan_sum.plan,
                outcome=outcome,
                inf_config=inf_config,
                model_digest=plan_sum.model_digest,
                run_id=run_id,
                events=events,
                t0=t0,
            )
            timings.acquire_ms = acq_ms
            ret_trace.embedding_calls += acq_calls

        tot_emb_toks = None
        emb_tok_note = None
        if ret_trace.embedding_calls > 0:
            if not ret_trace.embedding_tokens_missing and (acq_calls == 0 or acq_emb_toks is not None):
                tot_emb_toks = (ret_trace.embedding_input_tokens or 0) + (acq_emb_toks or 0)
            else:
                emb_tok_note = "prompt_eval_count_unavailable_from_embed_api"

        timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
        return ApiaExecutionTrace(
            outcome=outcome,
            plan=plan_sum.plan,
            initial_plan=plan_sum.initial_plan,
            initial_failure_category=plan_sum.initial_failure_category,
            retrieval_route="fallback_fresh_plan",
            binding_method=self.binding_mode.value if ret_trace.candidates else "none",
            compatibility_state=last_compat_state,
            compatibility_reason=last_compat_reason,
            fallback_triggered=True,
            planning_calls=plan_sum.planning_calls,
            repair_calls=plan_sum.repair_calls,
            embedding_calls=ret_trace.embedding_calls,
            binding_calls=bind_calls,
            acquisition_calls=acq_calls,
            input_tokens_initial=plan_sum.input_tokens_initial,
            output_tokens_initial=plan_sum.output_tokens_initial,
            repair_input_tokens=plan_sum.input_tokens_repair,
            repair_output_tokens=plan_sum.output_tokens_repair,
            binding_input_tokens=sum(bind_in_toks) if bind_in_toks else None,
            binding_output_tokens=sum(bind_out_toks) if bind_out_toks else None,
            embedding_input_tokens=tot_emb_toks,
            embedding_tokens_note=emb_tok_note,
            model_digest=plan_sum.model_digest,
            unsupported_options=plan_sum.unsupported_options,
            timings=timings,
            events=events,
            acquired_skill_id=acq_skill_id,
            acquired_skill_status=acq_skill_status,
        )

    def acquire_from_fresh_run(
        self,
        request: TaskRequest,
        workspace_dir: Path,
        inf_config: InferenceConfig,
        run_id: str | None = None,
    ) -> tuple[ExecutionOutcome, SkillIR | None, dict[str, Any]]:
        """Explicit offline/acquisition helper: fresh plan -> execute -> synthesize -> verify -> admit/reject."""
        t0 = time.perf_counter()
        events: list[dict[str, Any]] = []
        plan_sum = self.planner.plan(request, inf_config)
        if plan_sum.plan is None:
            out = ExecutionOutcome(
                status=TerminalStatus.FAILED_VALIDATION,
                failure_category=plan_sum.failure_category,
                error_message=plan_sum.error_message,
            )
            self.memory.record_acquisition_attempt(
                attempt_key=f"{run_id or 'acq'}_{request.task_id}",
                source_run_id=run_id,
                task_id=request.task_id,
                model_tag=inf_config.model_tag,
                outcome="failed_planning",
                reason=plan_sum.error_message or plan_sum.failure_category.value,
                cost={"planning_calls": plan_sum.planning_calls, "repair_calls": plan_sum.repair_calls},
            )
            return out, None, {"plan_summary": plan_sum}

        outcome = self.executor.execute(plan_sum.plan, request, workspace_dir)
        if outcome.status != TerminalStatus.COMPLETED:
            self.memory.record_acquisition_attempt(
                attempt_key=f"{run_id or 'acq'}_{request.task_id}",
                source_run_id=run_id,
                task_id=request.task_id,
                model_tag=inf_config.model_tag,
                outcome="failed_execution",
                reason=outcome.error_message or outcome.failure_category.value,
                cost={"planning_calls": plan_sum.planning_calls, "repair_calls": plan_sum.repair_calls},
            )
            return outcome, None, {"plan_summary": plan_sum}

        sid, st, acq_calls, acq_ms, _emb_toks = self._attempt_acquisition(
            request=request,
            plan=plan_sum.plan,
            outcome=outcome,
            inf_config=inf_config,
            model_digest=plan_sum.model_digest,
            run_id=run_id,
            events=events,
            t0=t0,
        )
        skill = self.memory.get_skill(sid) if sid else None
        return outcome, skill, {
            "plan_summary": plan_sum,
            "acquisition_calls": acq_calls,
            "acquisition_ms": acq_ms,
            "skill_status": st,
            "events": events,
        }

    def _attempt_acquisition(
        self,
        request: TaskRequest,
        plan: ExecutionPlan,
        outcome: ExecutionOutcome,
        inf_config: InferenceConfig,
        model_digest: str | None,
        run_id: str | None,
        events: list[dict[str, Any]],
        t0: float,
    ) -> tuple[str | None, str | None, int, float, int | None]:
        ta0 = time.perf_counter()
        cand, syn_msg = self.synthesizer.synthesize(
            request=request,
            plan=plan,
            outcome=outcome,
            source_model_tag=inf_config.model_tag,
            source_model_digest=model_digest,
            source_run_id=run_id,
            source_regime=self.skill_bank_origin,
        )
        if cand is None:
            self.memory.record_acquisition_attempt(
                attempt_key=f"{run_id or 'acq'}_{request.task_id}",
                source_run_id=run_id,
                task_id=request.task_id,
                model_tag=inf_config.model_tag,
                outcome="synthesis_rejected",
                reason=syn_msg,
            )
            self._event(events, t0, "acquisition_rejected", reason=syn_msg)
            return None, "synthesis_rejected", 0, (time.perf_counter() - ta0) * 1000.0, None

        self._event(events, t0, "candidate_synthesized", skill_id=cand.skill_id)
        if self.enable_acquisition_verification:
            verified_or_rejected, evidence = self.verifier.verify_and_admit(cand)
        else:
            verified_or_rejected = cand.model_copy(update={"status": SkillStatus.VERIFIED})
            evidence = {"probes_passed": 0, "probes_failed": 0, "metamorphic_passed": 0, "metamorphic_failed": 0, "rejection_reason": "verification_skipped_by_ablation"}
        stored, is_dup = self.memory.save_skill(verified_or_rejected)
        emb_calls = 0
        emb_toks: int | None = None

        if stored.status == SkillStatus.VERIFIED and not is_dup and self.embedding_model_tag:
            emb = self.provider.embed(self.embedding_model_tag, stored.canonical_instruction)
            emb_calls = 1
            emb_toks = emb.input_tokens
            if emb.success and emb.embedding:
                digest = self.embedding_model_digest or emb.model_digest or "unknown"
                self.memory.save_embedding(
                    stored.skill_id,
                    stored.version,
                    self.embedding_model_tag,
                    digest,
                    emb.embedding,
                )

        outcome_lbl = (
            "duplicate_existing"
            if is_dup
            else ("admitted" if stored.status == SkillStatus.VERIFIED else "rejected")
        )
        self.memory.record_acquisition_attempt(
            attempt_key=f"{run_id or 'acq'}_{request.task_id}",
            source_run_id=run_id,
            task_id=request.task_id,
            model_tag=inf_config.model_tag,
            outcome=outcome_lbl,
            reason=evidence.get("rejection_reason", "verified"),
            skill_id=stored.skill_id,
            skill_version=stored.version,
            probes_passed=int(evidence.get("probes_passed", 0)),
            probes_failed=int(evidence.get("probes_failed", 0)),
            metamorphic_passed=int(evidence.get("metamorphic_passed", 0)),
            metamorphic_failed=int(evidence.get("metamorphic_failed", 0)),
            cost={
                "embedding_calls": emb_calls,
                "embedding_tokens": emb_toks,
                "acquire_ms": round((time.perf_counter() - ta0) * 1000.0, 2),
            },
        )
        evt_name = "skill_admitted" if stored.status == SkillStatus.VERIFIED else "skill_rejected"
        self._event(events, t0, evt_name, skill_id=stored.skill_id, status=stored.status.value, duplicate=is_dup)
        return stored.skill_id, stored.status.value, emb_calls, (time.perf_counter() - ta0) * 1000.0, emb_toks
