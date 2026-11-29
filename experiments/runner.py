"""Config-driven experiment runner with SQLite checkpointing, append-only JSONL, and recovery."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from apia.baselines import (
    B0DeterministicRouter,
    B2ExactCacheRunner,
    B3SemanticCacheRunner,
    B4RagGuidanceRunner,
    BaselineTrace,
    PlanCacheStore,
)
from apia.contracts import (
    APPROVED_EMBEDDING_MODEL,
    AttemptRecord,
    BindingMode,
    ExecutionOutcome,
    ExecutionPlan,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    FailureCategory,
    InferenceConfig,
    InferenceOrigin,
    MonitoringScope,
    ResourceMeasurement,
    RunManifest,
    ScoringRecord,
    StageTimings,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import InferenceProvider, MockInferenceProvider, OllamaProvider
from apia.memory import ProceduralMemoryStore
from apia.monitoring import ResourceMonitor, capture_environmental_snapshot, check_disk_budget
from apia.planner import StructuredPlanner
from apia.runtime import ApiaProceduralEngine
from apia.understanding import TaskUnderstanding
from benchmark import BenchmarkTask, classify_qualification_failure, load_benchmark_tasks


def get_git_revision(repo_root: Path) -> str:
    """Return short git HEAD hash if repo exists, else 'uninitialized'."""
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "uninitialized"


def get_git_full_and_dirty(repo_root: Path) -> tuple[str | None, bool | None]:
    """Return (full_sha, is_dirty) for exact revision traceability (Phase 6 Sec 14)."""
    try:
        r_full = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), capture_output=True, text=True, timeout=3
        )
        r_stat = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(repo_root), capture_output=True, text=True, timeout=3
        )
        full = r_full.stdout.strip() if r_full.returncode == 0 else None
        dirty = bool(r_stat.stdout.strip()) if r_stat.returncode == 0 else None
        return full, dirty
    except Exception:
        return None, None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_mock_dev_pilot_handler() -> Any:
    """Deterministic mock handler covering the dev pilot tasks (strictly flagged InferenceOrigin.MOCK)."""
    from apia.contracts import InferenceRequest, InferenceResponse

    def _handle(req: InferenceRequest) -> InferenceResponse:
        prompt = req.user_prompt
        # Extract task_id from structured prompt
        task_id = ""
        filename = ""
        for line in prompt.splitlines():
            if line.startswith("Task ID: "):
                task_id = line.split("Task ID: ", 1)[1].strip()
            elif line.startswith("Artifact: "):
                art = json.loads(line.split("Artifact: ", 1)[1].strip())
                filename = art.get("filename", "")

        plan_map: dict[str, dict[str, Any]] = {
            "dev_csv_sum_01": {
                "action": "execute",
                "steps": [
                    {"tool": "read_csv", "args": {"file": filename}},
                    {"tool": "aggregate", "args": {"value": "revenue", "metric": "sum"}},
                ],
            },
            "dev_csv_group_mean_01": {
                "action": "execute",
                "steps": [
                    {"tool": "read_csv", "args": {"file": filename}},
                    {"tool": "filter_rows", "args": {"field": "status", "op": "eq", "value": "completed"}},
                    {"tool": "group_aggregate", "args": {"group_by": "region", "value": "revenue", "metric": "mean"}},
                    {"tool": "records_to_mapping", "args": {"key": "region", "value": "mean"}},
                ],
            },
            "dev_csv_sort_desc_01": {
                "action": "execute",
                "steps": [
                    {"tool": "read_csv", "args": {"file": filename}},
                    {"tool": "sort_rows", "args": {"by": "stock", "descending": True, "numeric": True}},
                    {"tool": "first_record", "args": {}},
                ],
            },
            "dev_csv_norm_01": {
                "action": "execute",
                "steps": [
                    {"tool": "read_csv", "args": {"file": filename}},
                    {"tool": "normalize_column", "args": {"field": "price", "method": "minmax"}},
                    {"tool": "first_record", "args": {}},
                ],
            },
            "dev_json_group_01": {
                "action": "execute",
                "steps": [
                    {"tool": "read_json", "args": {"file": filename}},
                    {"tool": "json_to_rows", "args": {"key_path": "records"}},
                    {"tool": "group_aggregate", "args": {"group_by": "env", "value": "cost", "metric": "sum"}},
                    {"tool": "records_to_mapping", "args": {"key": "env", "value": "sum"}},
                ],
            },
            "dev_txt_search_01": {
                "action": "execute",
                "steps": [
                    {"tool": "read_text", "args": {"file": filename}},
                    {"tool": "search_text", "args": {"query": "ERROR", "case_sensitive": False}},
                ],
            },
            "dev_txt_count_01": {
                "action": "execute",
                "steps": [
                    {"tool": "read_text", "args": {"file": filename}},
                    {"tool": "count_matches", "args": {"query": "INFO", "case_sensitive": False}},
                ],
            },
            "dev_invalid_missing_col_01": {
                "action": "reject",
                "steps": [],
                "reason": "Column 'profit' does not exist in sales_dev.csv",
            },
            "dev_ambiguous_01": {
                "action": "clarify",
                "steps": [],
                "reason": "Multiple numeric columns (units, revenue) exist; target column unspecified",
            },
        }
        payload = plan_map.get(
            task_id,
            {"action": "reject", "steps": [], "reason": f"No mock plan mapped for {task_id}"},
        )
        return InferenceResponse(
            origin=InferenceOrigin.MOCK,
            model_tag=req.config.model_tag,
            model_digest="mock-dev-pilot-v1",
            success=True,
            raw_text=json.dumps(payload),
            input_tokens=180,
            output_tokens=55,
            server_total_ms=2.0,
            client_e2e_ms=2.0,
        )

    return _handle


@dataclass(frozen=True)
class ScheduledSlot:
    """Single scheduled execution slot."""

    schedule_index: int
    attempt_id: str
    task_id: str
    repetition: int
    block_id: str


class ExperimentCheckpointStore:
    """Manages SQLite WAL checkpoints + append-only JSONL consistency."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.run_dir / "checkpoints.sqlite"
        self.jsonl_path = self.run_dir / "RAW_RUNS.jsonl"
        self.blocks_path = self.run_dir / "BLOCK_RESOURCES.jsonl"
        self.manifest_path = self.run_dir / "MANIFEST.json"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduled_attempts (
                    schedule_index INTEGER PRIMARY KEY,
                    attempt_id TEXT UNIQUE NOT NULL,
                    task_id TEXT NOT NULL,
                    repetition INTEGER NOT NULL,
                    block_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    terminal_status TEXT,
                    updated_utc TEXT NOT NULL
                )
                """
            )

    def write_manifest(self, manifest: RunManifest) -> None:
        self.manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    def read_manifest(self) -> RunManifest:
        return RunManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))

    def initialize_schedule(self, slots: list[ScheduledSlot]) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO scheduled_attempts
                (schedule_index, attempt_id, task_id, repetition, block_id, status, terminal_status, updated_utc)
                VALUES (?, ?, ?, ?, ?, 'pending', NULL, ?)
                """,
                [(s.schedule_index, s.attempt_id, s.task_id, s.repetition, s.block_id, now) for s in slots],
            )

    def existing_jsonl_attempt_ids(self) -> set[str]:
        if not self.jsonl_path.exists():
            return set()
        seen: set[str] = set()
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                seen.add(str(obj["attempt_id"]))
        return seen

    def reconcile_and_pending(self) -> list[ScheduledSlot]:
        """Reconcile JSONL with SQLite after crash so completed attempts are never duplicated."""
        recorded_ids = self.existing_jsonl_attempt_ids()
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            if recorded_ids:
                for aid in recorded_ids:
                    conn.execute(
                        "UPDATE scheduled_attempts SET status='completed', updated_utc=? WHERE attempt_id=? AND status='pending'",
                        (now, aid),
                    )
            rows = conn.execute(
                "SELECT schedule_index, attempt_id, task_id, repetition, block_id "
                "FROM scheduled_attempts WHERE status='pending' ORDER BY schedule_index ASC"
            ).fetchall()
        return [
            ScheduledSlot(schedule_index=r[0], attempt_id=r[1], task_id=r[2], repetition=r[3], block_id=r[4])
            for r in rows
        ]

    def append_attempt_record(self, record: AttemptRecord) -> None:
        """Append attempt record idempotently and mark checkpoint completed."""
        existing = self.existing_jsonl_attempt_ids()
        if record.attempt_id not in existing:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(record.model_dump_json() + "\n")
                f.flush()
                os.fsync(f.fileno())
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE scheduled_attempts SET status='completed', terminal_status=?, updated_utc=? WHERE attempt_id=?",
                (record.terminal_status.value, now, record.attempt_id),
            )

    def append_block_resource(self, block_record: dict[str, Any]) -> None:
        with self.blocks_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(block_record) + "\n")
            f.flush()

    def counts(self) -> tuple[int, int, int]:
        with self._connect() as conn:
            tot = conn.execute("SELECT COUNT(*) FROM scheduled_attempts").fetchone()[0]
            done = conn.execute("SELECT COUNT(*) FROM scheduled_attempts WHERE status='completed'").fetchone()[0]
            pend = conn.execute("SELECT COUNT(*) FROM scheduled_attempts WHERE status='pending'").fetchone()[0]
        return int(tot), int(done), int(pend)


class ExperimentRunner:
    """Executes configured experiments with resource monitoring, checkpoints, and disk guards."""

    def __init__(
        self,
        config: ExperimentConfig,
        provider: InferenceProvider | None = None,
        monitor: ResourceMonitor | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.config = config
        self.repo_root = (repo_root or Path(".")).resolve()
        if provider is not None:
            self.provider = provider
        elif config.inference_origin == InferenceOrigin.MOCK:
            self.provider = MockInferenceProvider(handler=build_mock_dev_pilot_handler())
        else:
            self.provider = OllamaProvider()

        self.monitor = monitor or ResourceMonitor(
            sampling_interval_ms=config.sampling_interval_ms,
            enable_gpu=config.enable_resource_monitoring,
        )
        self.executor = DeterministicExecutor(
            max_steps=config.max_plan_steps,
            execution_timeout_s=config.task_timeout_s,
        )
        self.executor.validator.enforce_semantic_alignment = config.enforce_semantic_alignment
        self.planner = StructuredPlanner(
            provider=self.provider,
            validator=self.executor.validator,
            max_repairs=config.max_repairs,
        )
        self._memory_store: ProceduralMemoryStore | None = None
        self._apia_engine: ApiaProceduralEngine | None = None
        self._plan_cache_store: PlanCacheStore | None = None
        self._b0_runner: B0DeterministicRouter | None = None
        self._b2_runner: B2ExactCacheRunner | None = None
        self._b3_runner: B3SemanticCacheRunner | None = None
        self._b4_runner: B4RagGuidanceRunner | None = None

        if config.mode in {ExperimentalMode.B5_STRUCTURAL, ExperimentalMode.B6_APIA_SLM}:
            self._init_apia_engine(disable_semantic=(config.mode == ExperimentalMode.B5_STRUCTURAL))
        elif config.mode == ExperimentalMode.B0_DETERMINISTIC:
            self._b0_runner = B0DeterministicRouter(self.executor)
        elif config.mode in {
            ExperimentalMode.B2_EXACT_STRICT,
            ExperimentalMode.B2_EXACT_FALLBACK,
            ExperimentalMode.B3_SEMANTIC_STRICT,
            ExperimentalMode.B3_SEMANTIC_FALLBACK,
            ExperimentalMode.B4_RAG_GUIDANCE,
        }:
            self._init_cache_or_rag_baseline()

    def _resolve_emb_digest(self) -> str | None:
        if self.provider.origin == InferenceOrigin.REAL_OLLAMA and self.config.embedding_model_tag:
            for e in self.provider.list_models(include_show=False):
                if e.name == self.config.embedding_model_tag:
                    return e.digest
        return None

    def _resolve_cache_path(self) -> Path:
        raw = self.config.plan_cache_path or self.config.memory_db_path
        if not raw:
            raise ValueError(f"Mode {self.config.mode.value} requires plan_cache_path (or memory_db_path)")
        p = Path(raw)
        return p if p.is_absolute() else (self.repo_root / p).resolve()

    def _init_cache_or_rag_baseline(self) -> None:
        cache_path = self._resolve_cache_path()
        self._plan_cache_store = PlanCacheStore(cache_path)
        emb_tag = self.config.embedding_model_tag or APPROVED_EMBEDDING_MODEL
        emb_digest = self._resolve_emb_digest()
        mode = self.config.mode
        if mode in {ExperimentalMode.B2_EXACT_STRICT, ExperimentalMode.B2_EXACT_FALLBACK}:
            self._b2_runner = B2ExactCacheRunner(
                cache_store=self._plan_cache_store,
                executor=self.executor,
                planner=self.planner,
                allow_fallback=(mode == ExperimentalMode.B2_EXACT_FALLBACK),
            )
        elif mode in {ExperimentalMode.B3_SEMANTIC_STRICT, ExperimentalMode.B3_SEMANTIC_FALLBACK}:
            self._b3_runner = B3SemanticCacheRunner(
                cache_store=self._plan_cache_store,
                provider=self.provider,
                executor=self.executor,
                planner=self.planner,
                embedding_model_tag=emb_tag,
                embedding_model_digest=emb_digest,
                semantic_threshold=self.config.semantic_threshold,
                max_candidates=self.config.max_retrieval_candidates,
                allow_fallback=(mode == ExperimentalMode.B3_SEMANTIC_FALLBACK),
                unguarded=self.config.b3_unguarded,
            )
        elif mode == ExperimentalMode.B4_RAG_GUIDANCE:
            self._b4_runner = B4RagGuidanceRunner(
                cache_store=self._plan_cache_store,
                provider=self.provider,
                executor=self.executor,
                planner=self.planner,
                embedding_model_tag=emb_tag,
                embedding_model_digest=emb_digest,
                semantic_threshold=self.config.semantic_threshold,
                max_candidates=self.config.max_retrieval_candidates,
                context_budget_chars=self.config.rag_context_budget_chars,
            )

    def _init_apia_engine(self, disable_semantic: bool = False) -> None:
        if self.config.regime == ExecutionRegime.FROZEN_MEMORY:
            if not self.config.frozen_snapshot_path:
                raise ValueError("FROZEN_MEMORY regime requires frozen_snapshot_path")
            snap = Path(self.config.frozen_snapshot_path)
            if not snap.is_absolute():
                snap = (self.repo_root / snap).resolve()
            raw_db = self.config.memory_db_path or f"{self.config.output_dir}/{self.config.experiment_id}_frozen.sqlite"
            db_path = Path(raw_db) if Path(raw_db).is_absolute() else (self.repo_root / raw_db).resolve()
            self._memory_store = ProceduralMemoryStore.from_frozen_snapshot(snap, db_path)
        else:
            raw_db = self.config.memory_db_path or f"{self.config.output_dir}/{self.config.experiment_id}_online.sqlite"
            db_path = Path(raw_db) if Path(raw_db).is_absolute() else (self.repo_root / raw_db).resolve()
            self._memory_store = ProceduralMemoryStore(db_path, frozen=False)

        sem_disabled = disable_semantic or (not self.config.enable_semantic_retrieval)
        emb_digest = None if sem_disabled else self._resolve_emb_digest()
        b_mode = (
            BindingMode.DETERMINISTIC
            if self.config.mode == ExperimentalMode.B5_STRUCTURAL
            else self.config.binding_mode
        )

        self._apia_engine = ApiaProceduralEngine(
            memory=self._memory_store,
            provider=self.provider,
            executor=self.executor,
            planner=self.planner,
            embedding_model_tag=None if sem_disabled else self.config.embedding_model_tag,
            embedding_model_digest=emb_digest,
            semantic_threshold=self.config.semantic_threshold,
            max_retrieval_candidates=self.config.max_retrieval_candidates,
            binding_mode=b_mode,
            regime=self.config.regime,
            skill_bank_origin=self.config.skill_bank_origin,
            allow_fallback_on_reuse_failure=self.config.allow_fallback_on_reuse_failure,
            disable_semantic=sem_disabled,
            enable_exact_lookup=self.config.enable_exact_lookup,
            enable_parameter_generalization=self.config.enable_parameter_generalization,
            enable_operational_compatibility=self.config.enable_operational_compatibility,
            enable_acquisition_verification=self.config.enable_acquisition_verification,
        )

    @staticmethod
    def load_config(path: Path) -> ExperimentConfig:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return ExperimentConfig.model_validate(data)

    def _build_schedule(self, tasks: list[BenchmarkTask], run_id: str) -> list[ScheduledSlot]:
        items: list[tuple[str, int]] = []
        for rep in range(1, self.config.repetitions + 1):
            rep_tasks = list(tasks)
            if self.config.shuffle_tasks:
                rng = random.Random(self.config.seed + rep)
                rng.shuffle(rep_tasks)
            for t in rep_tasks:
                items.append((t.task_id, rep))

        slots: list[ScheduledSlot] = []
        for idx, (tid, rep) in enumerate(items):
            blk_num = idx // self.config.block_size
            block_id = f"{run_id}_blk_{blk_num:03d}"
            attempt_id = f"{run_id}_a_{idx:05d}"
            slots.append(
                ScheduledSlot(
                    schedule_index=idx,
                    attempt_id=attempt_id,
                    task_id=tid,
                    repetition=rep,
                    block_id=block_id,
                )
            )
        return slots

    def _execute_single(
        self,
        slot: ScheduledSlot,
        task: BenchmarkTask,
        fixtures_root: Path,
        run_id: str,
        cfg_hash: str,
        bm_hash: str,
        src_rev: str,
    ) -> AttemptRecord:
        t_start_utc = datetime.now(UTC)
        e2e_t0 = time.perf_counter()

        u0 = time.perf_counter()
        public_req: TaskRequest = task.to_public_task_request(fixtures_root)
        tu = TaskUnderstanding.analyze(public_req)
        u_ms = (time.perf_counter() - u0) * 1000.0

        inf_cfg = InferenceConfig(
            model_tag=self.config.model_tag,
            num_ctx=self.config.num_ctx,
            think=self.config.think,
            keep_alive=self.config.keep_alive,
            num_gpu=self.config.num_gpu,
            num_thread=self.config.num_thread,
            seed=self.config.seed,
            timeout_seconds=self.config.task_timeout_s,
        )

        is_b0 = self.config.mode == ExperimentalMode.B0_DETERMINISTIC
        residency_before = (
            self.provider.get_residency()
            if (not is_b0 and self.provider.origin == InferenceOrigin.REAL_OLLAMA)
            else []
        )
        loaded_before = any(r.name == self.config.model_tag for r in residency_before)

        def _attach_res_metadata(res_meas: ResourceMeasurement) -> None:
            if not is_b0 and self.provider.origin == InferenceOrigin.REAL_OLLAMA:
                residency_after = self.provider.get_residency()
                matched_res = [r for r in residency_after if r.name == self.config.model_tag]
                res_meas.vram.model_loaded_before = loaded_before
                res_meas.vram.model_loaded_after = bool(matched_res)
                if matched_res:
                    if matched_res[0].size_bytes is not None:
                        res_meas.vram.ollama_reported_size_mb = matched_res[0].size_bytes / (1024 * 1024)
                    if matched_res[0].size_vram_bytes is not None:
                        res_meas.vram.ollama_reported_vram_mb = matched_res[0].size_vram_bytes / (1024 * 1024)
            if self._memory_store is not None:
                res_meas.storage.memory_db_bytes = self._memory_store.storage_metrics()["db_bytes"]
            elif self._plan_cache_store is not None:
                res_meas.storage.memory_db_bytes = self._plan_cache_store.storage_metrics()["db_bytes"]

        # B5_STRUCTURAL and B6_APIA_SLM share ApiaProceduralEngine cleanly
        if self.config.mode in {ExperimentalMode.B5_STRUCTURAL, ExperimentalMode.B6_APIA_SLM}:
            assert self._apia_engine is not None
            if self.config.enable_resource_monitoring:
                with self.monitor.monitor_session(scope=MonitoringScope.TASK, block_id=slot.block_id) as sess:
                    b6 = self._apia_engine.run_task(public_req, fixtures_root, inf_cfg, run_id=run_id)
                res_meas = sess.build_measurement()
            else:
                b6 = self._apia_engine.run_task(public_req, fixtures_root, inf_cfg, run_id=run_id)
                res_meas = ResourceMeasurement()
            _attach_res_metadata(res_meas)

            e2e_ms = (time.perf_counter() - e2e_t0) * 1000.0
            t_end_utc = datetime.now(UTC)
            out_shape = b6.outcome.output_type.value if b6.outcome.output_type is not None else None
            scoring = classify_qualification_failure(
                task=task,
                terminal_status=b6.outcome.status,
                failure_category=b6.outcome.failure_category,
                initial_failure_category=b6.initial_failure_category,
                initial_plan=b6.initial_plan,
                final_plan=b6.plan,
                actual_output=b6.outcome.output_payload,
                actual_output_type=out_shape,
            )
            b6.timings.e2e_ms = e2e_ms
            in_vals = [x for x in (b6.input_tokens_initial, b6.repair_input_tokens, b6.binding_input_tokens) if x is not None]
            out_vals = [x for x in (b6.output_tokens_initial, b6.repair_output_tokens, b6.binding_output_tokens) if x is not None]
            gen_calls = b6.planning_calls + b6.repair_calls + b6.binding_calls
            tot_calls = gen_calls + b6.embedding_calls
            return AttemptRecord(
                experiment_id=self.config.experiment_id,
                run_id=run_id,
                attempt_id=slot.attempt_id,
                task_id=task.task_id,
                task_family=task.task_family,
                task_category=task.task_category,
                task_complexity=task.complexity,
                model_tag=self.config.model_tag,
                model_digest=b6.model_digest,
                mode=self.config.mode,
                regime=self.config.regime,
                inference_origin=self.provider.origin,
                seed=self.config.seed,
                config_checksum=cfg_hash,
                benchmark_checksum=bm_hash,
                source_revision=src_rev,
                start_utc=t_start_utc,
                end_utc=t_end_utc,
                terminal_status=b6.outcome.status,
                failure_category=b6.outcome.failure_category,
                error_message=b6.outcome.error_message,
                selected_skill_id=b6.selected_skill_id,
                selected_skill_version=b6.selected_skill_version,
                retrieval_route=b6.retrieval_route,
                binding_method=b6.binding_method,
                verification_outcome=b6.verification_outcome,
                bound_parameters=b6.bound_parameters,
                compatibility_state=b6.compatibility_state,
                compatibility_reason=b6.compatibility_reason,
                fallback_triggered=b6.fallback_triggered,
                cache_hit=b6.selected_skill_id is not None if self.config.mode in {ExperimentalMode.B5_STRUCTURAL, ExperimentalMode.B6_APIA_SLM} else None,
                architecture_events=b6.events,
                planning_calls=b6.planning_calls,
                embedding_calls=b6.embedding_calls,
                binding_calls=b6.binding_calls,
                repair_calls=b6.repair_calls,
                acquisition_calls=b6.acquisition_calls,
                generative_inference_calls=gen_calls,
                total_model_api_calls=tot_calls,
                initial_plan_ms=b6.timings.plan_ms,
                initial_input_tokens=b6.input_tokens_initial,
                initial_output_tokens=b6.output_tokens_initial,
                repair_input_tokens=b6.repair_input_tokens,
                repair_output_tokens=b6.repair_output_tokens,
                binding_input_tokens=b6.binding_input_tokens,
                binding_output_tokens=b6.binding_output_tokens,
                embedding_input_tokens=b6.embedding_input_tokens,
                embedding_tokens_note=b6.embedding_tokens_note,
                input_tokens_total=0 if gen_calls == 0 else (sum(in_vals) if in_vals else None),
                output_tokens_total=0 if gen_calls == 0 else (sum(out_vals) if out_vals else None),
                initial_plan=b6.initial_plan,
                initial_failure_category=b6.initial_failure_category,
                plan=b6.plan,
                execution_result=b6.outcome.output_payload,
                step_traces=b6.outcome.step_traces,
                scoring=scoring,
                timings=b6.timings,
                resource_block_id=slot.block_id,
                resources=res_meas,
                unsupported_options=b6.unsupported_options,
            )

        # B0, B2, B3, B4 unified BaselineTrace path
        if self.config.mode in {
            ExperimentalMode.B0_DETERMINISTIC,
            ExperimentalMode.B2_EXACT_STRICT,
            ExperimentalMode.B2_EXACT_FALLBACK,
            ExperimentalMode.B3_SEMANTIC_STRICT,
            ExperimentalMode.B3_SEMANTIC_FALLBACK,
            ExperimentalMode.B4_RAG_GUIDANCE,
        }:
            def _run_base() -> BaselineTrace:
                if self._b0_runner is not None:
                    return self._b0_runner.run_task(public_req, fixtures_root)
                if self._b2_runner is not None:
                    return self._b2_runner.run_task(public_req, fixtures_root, inf_cfg)
                if self._b3_runner is not None:
                    return self._b3_runner.run_task(public_req, fixtures_root, inf_cfg)
                assert self._b4_runner is not None
                return self._b4_runner.run_task(public_req, fixtures_root, inf_cfg)

            if self.config.enable_resource_monitoring:
                with self.monitor.monitor_session(scope=MonitoringScope.TASK, block_id=slot.block_id) as sess:
                    tr = _run_base()
                res_meas = sess.build_measurement()
            else:
                tr = _run_base()
                res_meas = ResourceMeasurement()
            _attach_res_metadata(res_meas)

            e2e_ms = (time.perf_counter() - e2e_t0) * 1000.0
            t_end_utc = datetime.now(UTC)
            out_shape = tr.outcome.output_type.value if tr.outcome.output_type is not None else None
            scoring = classify_qualification_failure(
                task=task,
                terminal_status=tr.outcome.status,
                failure_category=tr.outcome.failure_category,
                initial_failure_category=tr.initial_failure_category,
                initial_plan=tr.initial_plan,
                final_plan=tr.plan,
                actual_output=tr.outcome.output_payload,
                actual_output_type=out_shape,
            )
            tr.timings.e2e_ms = e2e_ms
            in_vals = [x for x in (tr.input_tokens_initial, tr.repair_input_tokens) if x is not None]
            out_vals = [x for x in (tr.output_tokens_initial, tr.repair_output_tokens) if x is not None]
            gen_calls = 0 if is_b0 else (tr.planning_calls + tr.repair_calls)
            tot_calls = 0 if is_b0 else (gen_calls + tr.embedding_calls)
            return AttemptRecord(
                experiment_id=self.config.experiment_id,
                run_id=run_id,
                attempt_id=slot.attempt_id,
                task_id=task.task_id,
                task_family=task.task_family,
                task_category=task.task_category,
                task_complexity=task.complexity,
                model_tag="deterministic_b0" if is_b0 else self.config.model_tag,
                model_digest=None if is_b0 else tr.model_digest,
                mode=self.config.mode,
                regime=self.config.regime,
                inference_origin=InferenceOrigin.DETERMINISTIC_NO_LLM if is_b0 else self.provider.origin,
                seed=self.config.seed,
                config_checksum=cfg_hash,
                benchmark_checksum=bm_hash,
                source_revision=src_rev,
                start_utc=t_start_utc,
                end_utc=t_end_utc,
                terminal_status=tr.outcome.status,
                failure_category=tr.outcome.failure_category,
                error_message=tr.outcome.error_message,
                retrieval_route=tr.retrieval_route,
                binding_method="none",
                verification_outcome=tr.verification_outcome,
                compatibility_reason=tr.compatibility_reason,
                fallback_triggered=tr.fallback_triggered,
                cache_hit=tr.cache_hit,
                retrieved_example_ids=tr.retrieved_example_ids,
                rag_context_tokens_est=tr.rag_context_tokens_est,
                architecture_events=tr.events,
                planning_calls=tr.planning_calls,
                embedding_calls=tr.embedding_calls,
                repair_calls=tr.repair_calls,
                generative_inference_calls=gen_calls,
                total_model_api_calls=tot_calls,
                initial_plan_ms=tr.timings.plan_ms,
                initial_input_tokens=tr.input_tokens_initial,
                initial_output_tokens=tr.output_tokens_initial,
                repair_input_tokens=tr.repair_input_tokens,
                repair_output_tokens=tr.repair_output_tokens,
                embedding_input_tokens=tr.embedding_input_tokens,
                embedding_tokens_note=tr.embedding_tokens_note,
                input_tokens_total=0 if gen_calls == 0 else (sum(in_vals) if in_vals else None),
                output_tokens_total=0 if gen_calls == 0 else (sum(out_vals) if out_vals else None),
                initial_plan=tr.initial_plan,
                initial_failure_category=tr.initial_failure_category,
                plan=tr.plan,
                execution_result=tr.outcome.output_payload,
                step_traces=tr.outcome.step_traces,
                scoring=scoring,
                timings=tr.timings,
                resource_block_id=slot.block_id,
                resources=res_meas,
                unsupported_options=tr.unsupported_options,
            )

        # B1_FRESH: apply symmetric shared TaskUnderstanding pre-check first
        if not tu.valid_for_execution:
            exec_out = ExecutionOutcome(
                status=TerminalStatus.REJECTED_APPROPRIATELY,
                failure_category=tu.failure_category,
                error_message=tu.reason,
            )
            e2e_ms = (time.perf_counter() - e2e_t0) * 1000.0
            scoring = classify_qualification_failure(
                task=task,
                terminal_status=exec_out.status,
                failure_category=exec_out.failure_category,
                initial_failure_category=FailureCategory.NONE,
                initial_plan=None,
                final_plan=None,
                actual_output=None,
                actual_output_type=None,
            )
            return AttemptRecord(
                experiment_id=self.config.experiment_id,
                run_id=run_id,
                attempt_id=slot.attempt_id,
                task_id=task.task_id,
                task_family=task.task_family,
                task_category=task.task_category,
                task_complexity=task.complexity,
                model_tag=self.config.model_tag,
                mode=self.config.mode,
                regime=self.config.regime,
                inference_origin=self.provider.origin,
                seed=self.config.seed,
                config_checksum=cfg_hash,
                benchmark_checksum=bm_hash,
                source_revision=src_rev,
                start_utc=t_start_utc,
                end_utc=datetime.now(UTC),
                terminal_status=exec_out.status,
                failure_category=exec_out.failure_category,
                error_message=exec_out.error_message,
                input_tokens_total=0,
                output_tokens_total=0,
                embedding_tokens_note="not_used",
                retrieval_route="precheck_rejected",
                verification_outcome="rejected_precheck",
                compatibility_reason=tu.reason,
                scoring=scoring,
                timings=StageTimings(understand_ms=u_ms, e2e_ms=e2e_ms),
                resource_block_id=slot.block_id,
            )

        if self.config.enable_resource_monitoring:
            with self.monitor.monitor_session(scope=MonitoringScope.TASK, block_id=slot.block_id) as sess:
                plan_sum = self.planner.plan(public_req, inf_cfg)
                exec_out, exec_ms = self._run_planned_execution(
                    plan_sum.plan,
                    public_req,
                    fixtures_root,
                    plan_sum.failure_category,
                    plan_sum.error_message,
                )
            res_meas = sess.build_measurement()
        else:
            plan_sum = self.planner.plan(public_req, inf_cfg)
            exec_out, exec_ms = self._run_planned_execution(
                plan_sum.plan,
                public_req,
                fixtures_root,
                plan_sum.failure_category,
                plan_sum.error_message,
            )
            res_meas = ResourceMeasurement()

        if self.provider.origin == InferenceOrigin.REAL_OLLAMA:
            residency_after = self.provider.get_residency()
            matched_res = [r for r in residency_after if r.name == self.config.model_tag]
            res_meas.vram.model_loaded_before = loaded_before
            res_meas.vram.model_loaded_after = bool(matched_res)
            if matched_res:
                if matched_res[0].size_bytes is not None:
                    res_meas.vram.ollama_reported_size_mb = matched_res[0].size_bytes / (1024 * 1024)
                if matched_res[0].size_vram_bytes is not None:
                    res_meas.vram.ollama_reported_vram_mb = matched_res[0].size_vram_bytes / (1024 * 1024)

        e2e_ms = (time.perf_counter() - e2e_t0) * 1000.0
        t_end_utc = datetime.now(UTC)

        # Independent post-hoc oracle scoring (never seen by planner or executor)
        out_shape = exec_out.output_type.value if exec_out.output_type is not None else None
        scoring: ScoringRecord = classify_qualification_failure(
            task=task,
            terminal_status=exec_out.status,
            failure_category=exec_out.failure_category,
            initial_failure_category=plan_sum.initial_failure_category,
            initial_plan=plan_sum.initial_plan,
            final_plan=plan_sum.plan,
            actual_output=exec_out.output_payload,
            actual_output_type=out_shape,
        )

        timings = StageTimings(
            understand_ms=u_ms,
            plan_ms=plan_sum.initial_plan_ms,
            repair_ms=plan_sum.repair_ms,
            exec_ms=exec_ms,
            e2e_ms=e2e_ms,
        )

        return AttemptRecord(
            experiment_id=self.config.experiment_id,
            run_id=run_id,
            attempt_id=slot.attempt_id,
            task_id=task.task_id,
            task_family=task.task_family,
            task_category=task.task_category,
            task_complexity=task.complexity,
            model_tag=self.config.model_tag,
            model_digest=plan_sum.model_digest,
            mode=self.config.mode,
            regime=self.config.regime,
            inference_origin=self.provider.origin,
            seed=self.config.seed,
            config_checksum=cfg_hash,
            benchmark_checksum=bm_hash,
            source_revision=src_rev,
            start_utc=t_start_utc,
            end_utc=t_end_utc,
            terminal_status=exec_out.status,
            failure_category=exec_out.failure_category,
            error_message=exec_out.error_message,
            retrieval_route="fresh_planning",
            planning_calls=plan_sum.planning_calls,
            repair_calls=plan_sum.repair_calls,
            generative_inference_calls=plan_sum.planning_calls + plan_sum.repair_calls,
            total_model_api_calls=plan_sum.planning_calls + plan_sum.repair_calls,
            initial_plan_ms=plan_sum.initial_plan_ms,
            initial_input_tokens=plan_sum.input_tokens_initial,
            initial_output_tokens=plan_sum.output_tokens_initial,
            repair_input_tokens=plan_sum.input_tokens_repair,
            repair_output_tokens=plan_sum.output_tokens_repair,
            input_tokens_total=plan_sum.total_input_tokens,
            output_tokens_total=plan_sum.total_output_tokens,
            initial_plan=plan_sum.initial_plan,
            initial_failure_category=plan_sum.initial_failure_category,
            plan=plan_sum.plan,
            execution_result=exec_out.output_payload,
            step_traces=exec_out.step_traces,
            scoring=scoring,
            timings=timings,
            resource_block_id=slot.block_id,
            resources=res_meas,
            unsupported_options=plan_sum.unsupported_options,
        )

    def _run_planned_execution(
        self,
        plan: ExecutionPlan | None,
        request: TaskRequest,
        fixtures_root: Path,
        plan_fail_cat: FailureCategory,
        plan_err_msg: str | None,
    ) -> tuple[Any, float]:
        from apia.contracts import ExecutionOutcome

        if plan is None:
            status = (
                TerminalStatus.TIMEOUT
                if plan_fail_cat == FailureCategory.MODEL_TIMEOUT
                else (
                    TerminalStatus.FAILED_INFERENCE
                    if plan_fail_cat in {FailureCategory.MODEL_UNAVAILABLE, FailureCategory.UNSUPPORTED_OPTION}
                    else TerminalStatus.FAILED_VALIDATION
                )
            )
            return (
                ExecutionOutcome(
                    status=status,
                    failure_category=plan_fail_cat,
                    error_message=plan_err_msg,
                ),
                0.0,
            )

        t0 = time.perf_counter()
        outcome = self.executor.execute(plan, request, fixtures_root)
        return outcome, (time.perf_counter() - t0) * 1000.0

    def run(self, run_id: str | None = None, interrupt_after: int | None = None) -> Path:
        """Start a new run and execute scheduled blocks."""
        bm_path = (self.repo_root / self.config.benchmark_path).resolve()
        fixtures_root = bm_path.parent / "fixtures"
        tasks = load_benchmark_tasks(bm_path)
        if self.config.partition:
            tasks = [t for t in tasks if t.partition == self.config.partition]

        rid = run_id or f"{self.config.experiment_id}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        run_dir = (self.repo_root / self.config.output_dir / rid).resolve()
        store = ExperimentCheckpointStore(run_dir)

        slots = self._build_schedule(tasks, rid)
        store.initialize_schedule(slots)

        cfg_hash = sha256_text(self.config.model_dump_json())[:16]
        bm_hash = sha256_text(bm_path.read_text(encoding="utf-8"))[:16]
        src_rev = get_git_revision(self.repo_root)
        src_full, git_dirty = get_git_full_and_dirty(self.repo_root)

        manifest = RunManifest(
            experiment_id=self.config.experiment_id,
            run_id=rid,
            created_utc=datetime.now(UTC),
            status="running",
            source_revision=src_rev,
            source_revision_full=src_full,
            git_dirty=git_dirty,
            config_checksum=cfg_hash,
            benchmark_checksum=bm_hash,
            inference_origin=(
                InferenceOrigin.DETERMINISTIC_NO_LLM
                if self.config.mode == ExperimentalMode.B0_DETERMINISTIC
                else self.provider.origin
            ),
            model_tag=(
                "deterministic_b0"
                if self.config.mode == ExperimentalMode.B0_DETERMINISTIC
                else self.config.model_tag
            ),
            scheduled_attempts=len(slots),
            pending_attempts=len(slots),
            config=self.config,
        )
        store.write_manifest(manifest)
        return self._execute_pending(store, tasks, fixtures_root, interrupt_after=interrupt_after)

    def resume(self, run_dir: Path, interrupt_after: int | None = None) -> Path:
        """Resume an interrupted run idempotently without duplicating completed records."""
        store = ExperimentCheckpointStore(run_dir.resolve())
        manifest = store.read_manifest()
        bm_path = (self.repo_root / manifest.config.benchmark_path).resolve()
        fixtures_root = bm_path.parent / "fixtures"
        tasks = load_benchmark_tasks(bm_path)
        if manifest.config.partition:
            tasks = [t for t in tasks if t.partition == manifest.config.partition]
        return self._execute_pending(store, tasks, fixtures_root, interrupt_after=interrupt_after)

    def _execute_pending(
        self,
        store: ExperimentCheckpointStore,
        tasks: list[BenchmarkTask],
        fixtures_root: Path,
        interrupt_after: int | None = None,
    ) -> Path:
        manifest = store.read_manifest()
        task_map = {t.task_id: t for t in tasks}
        pending = store.reconcile_and_pending()

        # Group pending slots into contiguous blocks for block-level energy capture
        blocks: dict[str, list[ScheduledSlot]] = {}
        for s in pending:
            blocks.setdefault(s.block_id, []).append(s)

        executed_this_call = 0
        aborted_low_disk = False
        interrupted = False

        # Deployment-realistic B0 option: unload resident models before baseline & execution
        if (
            self.config.mode == ExperimentalMode.B0_DETERMINISTIC
            and self.config.unload_models_before_b0
            and isinstance(self.provider, OllamaProvider)
        ):
            try:
                for res_entry in self.provider.get_residency():
                    self.provider.unload_model(res_entry.name)
                time.sleep(0.5)
            except Exception:
                pass

        # Measure verified idle GPU baseline once pre-run (not mid-tail between blocks)
        idle_w: float | None = None
        idle_valid = False
        idle_note: str | None = None
        if self.config.enable_resource_monitoring:
            idle_w, idle_valid, idle_note = self.monitor.measure_verified_idle_baseline(
                sample_s=1.5,
                max_wait_s=self.config.idle_stabilization_max_wait_s,
            )

        for block_id, blk_slots in blocks.items():
            free_gb, disk_state = check_disk_budget(
                store.run_dir,
                warn_gb=self.config.low_disk_warn_gb,
                abort_gb=self.config.low_disk_abort_gb,
            )
            if disk_state == "abort":
                aborted_low_disk = True
                break

            env_before = (
                capture_environmental_snapshot(self.provider, store.run_dir)
                if self.config.enable_resource_monitoring
                else None
            )

            with self.monitor.monitor_session(
                scope=MonitoringScope.BLOCK,
                block_id=block_id,
                idle_power_w=idle_w,
                idle_baseline_valid=idle_valid,
                idle_uncertainty_note=idle_note,
                post_tail_cooldown_s=self.config.post_block_cooldown_s if self.config.enable_resource_monitoring else 0.0,
            ) as blk_sess:
                for slot in blk_slots:
                    if interrupt_after is not None and executed_this_call >= interrupt_after:
                        interrupted = True
                        break
                    task = task_map[slot.task_id]
                    rec = self._execute_single(
                        slot=slot,
                        task=task,
                        fixtures_root=fixtures_root,
                        run_id=manifest.run_id,
                        cfg_hash=manifest.config_checksum,
                        bm_hash=manifest.benchmark_checksum,
                        src_rev=manifest.source_revision,
                    )
                    store.append_attempt_record(rec)
                    executed_this_call += 1
                    if rec.model_digest and not manifest.model_digest:
                        manifest.model_digest = rec.model_digest
                    # After timeout/inference error on real Ollama, verify runtime health before continuing
                    if (
                        self.provider.origin == InferenceOrigin.REAL_OLLAMA
                        and rec.terminal_status in {TerminalStatus.TIMEOUT, TerminalStatus.FAILED_INFERENCE}
                    ):
                        ok, _err = self.provider.health_check()
                        if not ok:
                            interrupted = True
                            break

            blk_res = blk_sess.build_measurement()
            blk_res.storage.disk_free_after_gb = free_gb
            env_after = (
                capture_environmental_snapshot(self.provider, store.run_dir)
                if self.config.enable_resource_monitoring
                else None
            )
            store.append_block_resource(
                {
                    "block_id": block_id,
                    "task_ids": [s.task_id for s in blk_slots[:executed_this_call]] if interrupted else [s.task_id for s in blk_slots],
                    "attempt_ids": [s.attempt_id for s in blk_slots],
                    "environment_before": env_before,
                    "environment_after": env_after,
                    "resources": blk_res.model_dump(mode="json"),
                }
            )
            if interrupted:
                break

        _tot, done, pend = store.counts()
        manifest.completed_attempts = done
        manifest.pending_attempts = pend
        if aborted_low_disk:
            manifest.status = "aborted_low_disk"
        elif interrupted or pend > 0:
            manifest.status = "interrupted"
        else:
            manifest.status = "completed"
            manifest.completed_utc = datetime.now(UTC)
        store.write_manifest(manifest)
        return store.run_dir


def audit_run_completeness(run_dir: Path) -> dict[str, Any]:
    """Verify manifest, SQLite checkpoint, and RAW_RUNS.jsonl reconcile with zero duplicates."""
    store = ExperimentCheckpointStore(run_dir.resolve())
    manifest = store.read_manifest()
    tot, done, pend = store.counts()
    lines = [
        json.loads(ln)
        for ln in store.jsonl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ] if store.jsonl_path.exists() else []
    ids = [str(x["attempt_id"]) for x in lines]
    unique_ids = set(ids)
    return {
        "run_id": manifest.run_id,
        "manifest_status": manifest.status,
        "scheduled_attempts": manifest.scheduled_attempts,
        "sqlite_total": tot,
        "sqlite_completed": done,
        "sqlite_pending": pend,
        "jsonl_records": len(lines),
        "jsonl_unique_attempt_ids": len(unique_ids),
        "duplicate_count": len(ids) - len(unique_ids),
        "complete_and_consistent": (
            tot == manifest.scheduled_attempts
            and pend == 0
            and len(lines) == tot
            and len(unique_ids) == tot
        ),
    }
