"""Hierarchical retrieval pipeline: Exact -> Structural/Schema Filter -> Semantic Ranking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from apia.contracts import (
    EMBEDDING_INDEX_VERSION,
    RetrievalCandidate,
    SkillIR,
    TaskRequest,
)
from apia.inference import InferenceProvider
from apia.memory import ProceduralMemoryStore
from apia.verification import CompatibilityVerifier


@dataclass
class RetrievalTrace:
    """Detailed stage-by-stage timing, call accounting, and filtering diagnostics."""

    candidates: list[RetrievalCandidate] = field(default_factory=list)
    route_taken: str = "miss"
    exact_ms: float = 0.0
    struct_ms: float = 0.0
    embed_ms: float = 0.0
    sem_ms: float = 0.0
    embedding_calls: int = 0
    embedding_input_tokens: int | None = None
    embedding_tokens_missing: bool = False
    embedding_skipped_reason: str | None = None
    index_warnings: list[str] = field(default_factory=list)
    stage2_survivor_count: int = 0


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class HierarchicalRetriever:
    """Three-stage measurable retrieval avoiding unnecessary embedding inference."""

    def __init__(
        self,
        memory: ProceduralMemoryStore,
        compat: CompatibilityVerifier,
        provider: InferenceProvider | None = None,
        embedding_model_tag: str | None = None,
        embedding_model_digest: str | None = None,
        semantic_threshold: float = 0.70,
        max_candidates: int = 3,
        disable_semantic: bool = False,
        enable_exact_lookup: bool = True,
        enable_parameter_generalization: bool = True,
    ) -> None:
        self.memory = memory
        self.compat = compat
        self.provider = provider
        self.embedding_model_tag = embedding_model_tag
        self.embedding_model_digest = embedding_model_digest
        self.semantic_threshold = semantic_threshold
        self.max_candidates = max_candidates
        self.disable_semantic = disable_semantic
        self.enable_exact_lookup = enable_exact_lookup
        self.enable_parameter_generalization = enable_parameter_generalization

    def retrieve(self, request: TaskRequest) -> RetrievalTrace:
        trace = RetrievalTrace()
        active: list[SkillIR] = self.memory.list_active_skills()
        if not active:
            trace.embedding_skipped_reason = "empty_skill_bank"
            return trace

        # Stage 1: Exact normalized instruction lookup (must still pass preliminary compat!)
        t0 = time.perf_counter()
        exact_hits: list[RetrievalCandidate] = []
        if self.enable_exact_lookup:
            norm_q = ProceduralMemoryStore.normalize_instruction(request.instruction)
            for sk in active:
                if ProceduralMemoryStore.normalize_instruction(sk.canonical_instruction) == norm_q:
                    pre = self.compat.check_preliminary(request, sk)
                    if pre.valid:
                        exact_hits.append(
                            RetrievalCandidate(
                                skill=sk,
                                stage="exact",
                                semantic_score=1.0,
                                structural_reason="exact_normalized_match_and_prelim_compat",
                            )
                        )
        trace.exact_ms = (time.perf_counter() - t0) * 1000.0
        if exact_hits:
            trace.candidates = exact_hits[: self.max_candidates]
            trace.route_taken = "exact"
            trace.embedding_skipped_reason = "resolved_at_exact_stage"
            return trace

        if not self.enable_parameter_generalization:
            trace.route_taken = "miss_param_gen_disabled"
            trace.embedding_skipped_reason = "parameter_generalization_disabled"
            return trace

        # Stage 2: Lightweight structural & operational-constraint filtering
        t1 = time.perf_counter()
        struct_survivors: list[SkillIR] = []
        for sk in active:
            pre = self.compat.check_preliminary(request, sk)
            if pre.valid:
                struct_survivors.append(sk)
        trace.struct_ms = (time.perf_counter() - t1) * 1000.0
        trace.stage2_survivor_count = len(struct_survivors)

        if not struct_survivors:
            trace.route_taken = "miss_stage2_structural"
            trace.embedding_skipped_reason = "zero_structural_survivors"
            return trace

        # Stage 3: Semantic ranking over Stage-2 survivors only (when embedder enabled)
        if self.disable_semantic or self.provider is None or not self.embedding_model_tag:
            ranked_struct = sorted(
                struct_survivors,
                key=lambda s: (-len(s.signature.parameter_roles), s.skill_id, -s.version),
            )
            trace.route_taken = "structural_only"
            trace.embedding_skipped_reason = (
                "disabled_by_b5_structural_mode" if self.disable_semantic else "no_embedding_model_configured"
            )
            trace.candidates = [
                RetrievalCandidate(
                    skill=sk,
                    stage="structural",
                    structural_reason=(
                        "b5_structural_compat_without_semantic"
                        if self.disable_semantic
                        else "passed_preliminary_compatibility"
                    ),
                )
                for sk in ranked_struct[: self.max_candidates]
            ]
            return trace

        te0 = time.perf_counter()
        emb_resp = self.provider.embed(self.embedding_model_tag, request.instruction)
        trace.embed_ms = (time.perf_counter() - te0) * 1000.0
        trace.embedding_calls = 1
        emb_tok_sum = 0
        if emb_resp.input_tokens is not None:
            emb_tok_sum += emb_resp.input_tokens
        else:
            trace.embedding_tokens_missing = True

        if not emb_resp.success or not emb_resp.embedding:
            trace.route_taken = "structural_embed_fallback"
            trace.embedding_skipped_reason = f"embed_failed:{emb_resp.error_category.value}"
            trace.candidates = [
                RetrievalCandidate(skill=sk, stage="structural", structural_reason="embed_unavailable_fallback")
                for sk in struct_survivors[: self.max_candidates]
            ]
            return trace

        q_vec = np.asarray(emb_resp.embedding, dtype=float)
        actual_dim = int(q_vec.size)
        digest = self.embedding_model_digest or emb_resp.model_digest or "unknown"

        ts0 = time.perf_counter()
        cached_vecs, index_warnings = self.memory.get_compatible_embeddings(
            model_tag=self.embedding_model_tag,
            model_digest=digest,
            expected_dim=actual_dim,
            index_version=EMBEDDING_INDEX_VERSION,
        )
        trace.index_warnings = index_warnings

        scored: list[tuple[float, str, int, SkillIR]] = []
        for sk in struct_survivors:
            vec = cached_vecs.get((sk.skill_id, sk.version))
            if vec is None:
                # Never silently pad or truncate; if uncached in mutable mode, skip or compute once if mutable
                if not self.memory.frozen:
                    sk_emb = self.provider.embed(self.embedding_model_tag, sk.canonical_instruction)
                    trace.embedding_calls += 1
                    if sk_emb.input_tokens is not None:
                        emb_tok_sum += sk_emb.input_tokens
                    else:
                        trace.embedding_tokens_missing = True
                    if sk_emb.success and sk_emb.embedding and len(sk_emb.embedding) == actual_dim:
                        self.memory.save_embedding(
                            sk.skill_id,
                            sk.version,
                            self.embedding_model_tag,
                            digest,
                            sk_emb.embedding,
                            EMBEDDING_INDEX_VERSION,
                        )
                        vec = sk_emb.embedding
                if vec is None:
                    continue
            score = _cosine(q_vec, np.asarray(vec, dtype=float))
            if score >= self.semantic_threshold:
                scored.append((score, sk.skill_id, sk.version, sk))

        # Deterministic descending ranking with stable tie-breaker
        trace.embedding_input_tokens = None if trace.embedding_tokens_missing else emb_tok_sum
        scored.sort(key=lambda item: (-item[0], item[1], -item[2]))
        trace.sem_ms = (time.perf_counter() - ts0) * 1000.0
        if scored:
            trace.route_taken = "semantic"
            trace.candidates = [
                RetrievalCandidate(
                    skill=item[3],
                    stage="semantic",
                    semantic_score=round(item[0], 6),
                    structural_reason="stage2_compat_and_semantic_ranked",
                )
                for item in scored[: self.max_candidates]
            ]
        else:
            trace.route_taken = "miss_below_threshold"
        return trace
