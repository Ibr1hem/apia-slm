"""Typed contracts, execution schemas, telemetry records, and Phase 4 interfaces."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from apia.contracts.enums import (
    ArtifactKind,
    BindingMode,
    DataEnvelopeType,
    EnergyMethod,
    ExecutionRegime,
    ExperimentalMode,
    FailureCategory,
    InferenceOrigin,
    MonitoringScope,
    SkillBankOrigin,
    SkillStatus,
    TerminalStatus,
)

SCHEMA_VERSION = "2.1.0"
SKILL_IR_VERSION = "1.0.0"
EXECUTOR_COMPAT_VERSION = "0.2.0"
EMBEDDING_INDEX_VERSION = "1.0.0"

APPROVED_LANGUAGE_MODELS: tuple[str, ...] = (
    "lfm3:1.7b-q4_K_M",
    "qwen3.5:2b-q4_K_M",
    "granite4.2:3b-q4_K_M",
    "qwen3.5:4b-q4_K_M",
    "qwen3.5:9b-q4_K_M",
)
APPROVED_EMBEDDING_MODEL = "embeddinggemma-2:270m"


class StrictModel(BaseModel):
    """Base model forbidding unexpected extra fields."""

    model_config = ConfigDict(extra="forbid", frozen=False)


class ColumnSchema(StrictModel):
    """Schema metadata for a tabular column."""

    name: str
    inferred_type: Literal["numeric", "string", "boolean", "empty"]
    null_count: int = 0


class InputArtifact(StrictModel):
    """Metadata describing an input file inside an isolated task workspace."""

    artifact_id: str
    filename: str
    kind: ArtifactKind
    size_bytes: int
    sha256: str
    row_count: int | None = None
    columns: list[ColumnSchema] = Field(default_factory=list)
    json_top_keys: list[str] = Field(default_factory=list)
    line_count: int | None = None
    metadata_error: str | None = None


class TaskRequest(StrictModel):
    """Candidate-visible task request (must never contain hidden reference data)."""

    schema_version: str = SCHEMA_VERSION
    task_id: str
    instruction: str = Field(min_length=1, max_length=4000)
    artifact: InputArtifact


class ToolParameterSpec(StrictModel):
    """Declarative parameter specification for a registry tool."""

    name: str
    param_type: Literal["string", "integer", "number", "boolean", "string_list", "enum"]
    required: bool = True
    description: str
    allowed_values: list[str] | None = None
    default: Any = None


class ToolDefinition(StrictModel):
    """Public specification of an allowlisted deterministic tool."""

    name: str
    description: str
    input_types: list[DataEnvelopeType]
    output_type: DataEnvelopeType
    parameters: list[ToolParameterSpec] = Field(default_factory=list)
    is_source_reader: bool = False


class DataEnvelope(StrictModel):
    """Typed intermediate value flowing through the deterministic pipeline."""

    envelope_type: DataEnvelopeType
    payload: Any
    row_count: int | None = None
    byte_size: int = 0


class PlanStep(StrictModel):
    """Single tool invocation in a bounded linear execution plan."""

    tool: str = Field(min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)


class ExecutionPlan(StrictModel):
    """Structured plan emitted by a planner, deterministic router, or skill binder."""

    action: Literal["execute", "clarify", "reject"] = "execute"
    steps: list[PlanStep] = Field(default_factory=list)
    reason: str | None = None


class ValidationOutcome(StrictModel):
    """Result of validating a structured plan or candidate output."""

    valid: bool
    failure_category: FailureCategory = FailureCategory.NONE
    message: str = ""
    step_index: int | None = None


class ExecutionStepTrace(StrictModel):
    """Per-step execution record from the deterministic executor."""

    step_index: int
    tool: str
    args: dict[str, Any]
    input_type: DataEnvelopeType | None = None
    output_type: DataEnvelopeType | None = None
    duration_ms: float
    status: Literal["ok", "error"]
    error_code: FailureCategory = FailureCategory.NONE
    error_message: str | None = None


class ExecutionOutcome(StrictModel):
    """Terminal result produced by running an execution plan."""

    status: TerminalStatus
    failure_category: FailureCategory = FailureCategory.NONE
    error_message: str | None = None
    output_type: DataEnvelopeType | None = None
    output_payload: Any = None
    step_traces: list[ExecutionStepTrace] = Field(default_factory=list)
    total_exec_ms: float = 0.0


class InferenceConfig(StrictModel):
    """Explicit generation & runtime configuration sent to an inference provider."""

    model_tag: str
    temperature: float = 0.0
    seed: int | None = 42
    num_ctx: int = 4096
    num_predict: int = 512
    think: bool | None = False
    keep_alive: str = "15m"
    num_gpu: int | None = None
    num_thread: int | None = None
    timeout_seconds: float = 60.0


class InferenceRequest(StrictModel):
    """Structured prompt/schema request to a local or mock inference provider."""

    purpose: Literal["plan", "repair", "bind", "embed"]
    config: InferenceConfig
    system_prompt: str = ""
    user_prompt: str
    json_schema: dict[str, Any] | None = None


class InferenceResponse(StrictModel):
    """Captured response and server/client timing metadata from inference."""

    origin: InferenceOrigin
    model_tag: str
    model_digest: str | None = None
    success: bool
    raw_text: str = ""
    thinking_text: str | None = None
    embedding: list[float] | None = None
    error_category: FailureCategory = FailureCategory.NONE
    error_message: str | None = None
    unsupported_options: list[str] = Field(default_factory=list)
    # Token accounting (None when unavailable)
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Server-reported nanosecond timings converted to ms
    server_total_ms: float | None = None
    server_load_ms: float | None = None
    server_prompt_eval_ms: float | None = None
    server_eval_ms: float | None = None
    # Client wall-clock request time
    client_e2e_ms: float = 0.0
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class StageTimings(StrictModel):
    """Non-overlapping monotonic stage durations (milliseconds)."""

    understand_ms: float = 0.0
    retrieve_exact_ms: float = 0.0
    retrieve_struct_ms: float = 0.0
    embed_ms: float = 0.0
    retrieve_sem_ms: float = 0.0
    compat_ms: float = 0.0
    bind_ms: float = 0.0
    plan_ms: float = 0.0
    repair_ms: float = 0.0
    exec_ms: float = 0.0
    verify_ms: float = 0.0
    acquire_ms: float = 0.0
    e2e_ms: float = 0.0


class CpuMetrics(StrictModel):
    """CPU telemetry (never fabricates CPU energy)."""

    scope: MonitoringScope = MonitoringScope.UNAVAILABLE
    logical_cores: int | None = None
    system_cpu_pct_avg: float | None = None
    system_cpu_pct_peak_sampled: float | None = None
    tracked_user_time_s: float | None = None
    tracked_kernel_time_s: float | None = None
    tracked_total_cpu_time_s: float | None = None
    tracked_cpu_pct_avg_1core: float | None = None
    tracked_cpu_pct_peak_sampled_1core: float | None = None
    exited_child_processes_lost: int = 0
    unavailable_reasons: dict[str, str] = Field(default_factory=dict)


class RamMetrics(StrictModel):
    """System RAM and deduplicated process memory telemetry."""

    total_physical_mb: float | None = None
    available_min_mb: float | None = None
    system_used_baseline_mb: float | None = None
    system_used_avg_mb: float | None = None
    system_used_peak_sampled_mb: float | None = None
    tracked_rss_peak_sampled_mb: float | None = None
    tracked_uss_peak_sampled_mb: float | None = None
    incremental_system_ram_peak_mb: float | None = None
    swap_used_delta_mb: float | None = None
    pages_per_sec_avg: float | None = None
    unavailable_reasons: dict[str, str] = Field(default_factory=dict)


class GpuMetrics(StrictModel):
    """Device-level NVIDIA NVML GPU metrics (WDDM-aware)."""

    device_name: str | None = None
    driver_version: str | None = None
    gpu_util_pct_avg: float | None = None
    gpu_util_pct_peak_sampled: float | None = None
    mem_activity_pct_avg: float | None = None
    temp_c_avg: float | None = None
    temp_c_peak_sampled: float | None = None
    graphics_clock_mhz_avg: float | None = None
    power_w_avg: float | None = None
    power_w_peak_sampled: float | None = None
    throttle_events_observed: list[str] = Field(default_factory=list)
    unavailable_reasons: dict[str, str] = Field(default_factory=dict)


class VramMetrics(StrictModel):
    """Device-level VRAM + Ollama reported residency metadata."""

    total_vram_mb: float | None = None
    baseline_vram_used_mb: float | None = None
    avg_vram_used_mb: float | None = None
    peak_sampled_vram_used_mb: float | None = None
    available_min_vram_mb: float | None = None
    ollama_reported_size_mb: float | None = None
    ollama_reported_vram_mb: float | None = None
    model_loaded_before: bool | None = None
    model_loaded_after: bool | None = None
    unavailable_reasons: dict[str, str] = Field(default_factory=dict)


class GpuEnergyMetrics(StrictModel):
    """GPU board energy measurements (distinct from total-system energy)."""

    scope: MonitoringScope = MonitoringScope.UNAVAILABLE
    method: EnergyMethod = EnergyMethod.UNAVAILABLE
    block_id: str | None = None
    raw_energy_start_mj: int | None = None
    raw_energy_end_mj: int | None = None
    gross_gpu_energy_j: float | None = None
    idle_baseline_power_w: float | None = None
    baseline_adjusted_gpu_energy_j: float | None = None
    baseline_valid: bool = False
    baseline_uncertainty_note: str | None = None
    post_tail_cooldown_s: float = 0.0
    tail_energy_j: float | None = None
    integration_fallback_energy_j: float | None = None
    low_resolution_flag: bool = False
    counter_reset_detected: bool = False
    unavailable_reason: str | None = None


class StorageMetrics(StrictModel):
    """Storage and I/O measurements."""

    disk_free_before_gb: float | None = None
    disk_free_after_gb: float | None = None
    memory_db_bytes: int | None = None
    raw_log_bytes: int | None = None


class ResourceMeasurement(StrictModel):
    """Complete resource telemetry bundle attached to an attempt or block."""

    requested_interval_ms: int = 100
    actual_sample_count: int = 0
    actual_sampling_hz: float | None = None
    missed_samples: int = 0
    duration_s: float = 0.0
    cpu: CpuMetrics = Field(default_factory=CpuMetrics)
    ram: RamMetrics = Field(default_factory=RamMetrics)
    gpu: GpuMetrics = Field(default_factory=GpuMetrics)
    vram: VramMetrics = Field(default_factory=VramMetrics)
    energy: GpuEnergyMetrics = Field(default_factory=GpuEnergyMetrics)
    storage: StorageMetrics = Field(default_factory=StorageMetrics)


class ExperimentConfig(StrictModel):
    """Configuration driving a reproducible experiment execution."""

    schema_version: str = SCHEMA_VERSION
    experiment_id: str
    description: str = ""
    mode: ExperimentalMode
    regime: ExecutionRegime = ExecutionRegime.NONE
    inference_origin: InferenceOrigin = InferenceOrigin.MOCK
    model_tag: str
    embedding_model_tag: str | None = None
    partition: str = "dev"
    repetitions: int = Field(default=1, ge=1)
    seed: int = 42
    shuffle_tasks: bool = False
    counterbalance_blocks: bool = False
    block_size: int = Field(default=10, ge=1)
    max_plan_steps: int = Field(default=12, ge=1, le=20)
    max_repairs: int = Field(default=1, ge=0, le=3)
    num_ctx: int = 4096
    think: bool | None = False
    keep_alive: str = "15m"
    num_gpu: int | None = None
    num_thread: int | None = None
    task_timeout_s: float = 60.0
    sampling_interval_ms: int = 100
    enable_resource_monitoring: bool = True
    post_block_cooldown_s: float = 2.0
    idle_stabilization_max_wait_s: float = 12.0
    low_disk_warn_gb: float = 8.0
    low_disk_abort_gb: float = 6.0
    # Phase 4/5 procedural memory, cache, RAG & retrieval configuration
    binding_mode: BindingMode = BindingMode.DETERMINISTIC
    skill_bank_origin: SkillBankOrigin = SkillBankOrigin.NATIVE
    frozen_snapshot_path: str | None = None
    memory_db_path: str | None = None
    acquisition_ledger_path: str | None = None
    plan_cache_path: str | None = None
    semantic_threshold: float = 0.70
    max_retrieval_candidates: int = 3
    allow_fallback_on_reuse_failure: bool = True
    b3_unguarded: bool = False
    rag_context_budget_chars: int = 3200
    enforce_semantic_alignment: bool = True
    unload_models_before_b0: bool = False
    # Phase 7 controlled single-component ablation switches (all enabled by default)
    enable_exact_lookup: bool = True
    enable_semantic_retrieval: bool = True
    enable_parameter_generalization: bool = True
    enable_operational_compatibility: bool = True
    enable_acquisition_verification: bool = True
    benchmark_path: str
    output_dir: str = "runs"


class ScoringRecord(StrictModel):
    """Post-hoc independent evaluation outcome (never exposed to executing agent)."""

    scored: bool = False
    correct: bool | None = None
    appropriate_rejection: bool | None = None
    appropriate_clarification: bool | None = None
    initial_json_valid: bool | None = None
    final_json_valid: bool | None = None
    initial_plan_valid: bool | None = None
    final_plan_valid: bool | None = None
    failure_class: str | None = None
    oracle_status: str = "not_scored"
    notes: str = ""


class AttemptRecord(StrictModel):
    """Immutable raw record for a single scheduled task execution attempt."""

    schema_version: str = SCHEMA_VERSION
    experiment_id: str
    run_id: str
    attempt_id: str
    logical_attempt_number: int = 1
    retry_of_attempt_id: str | None = None
    task_id: str
    task_family: str
    task_category: str
    task_complexity: Literal["single_step", "multi_step", "control"] = "single_step"
    model_tag: str
    model_digest: str | None = None
    mode: ExperimentalMode
    regime: ExecutionRegime
    inference_origin: InferenceOrigin
    seed: int
    config_checksum: str
    benchmark_checksum: str
    source_revision: str
    start_utc: datetime
    end_utc: datetime
    terminal_status: TerminalStatus
    failure_category: FailureCategory = FailureCategory.NONE
    error_message: str | None = None
    selected_skill_id: str | None = None
    selected_skill_version: int | None = None
    retrieval_route: str = "none"
    binding_method: str = "none"
    verification_outcome: str = "not_applicable"
    planning_calls: int = 0
    embedding_calls: int = 0
    binding_calls: int = 0
    binding_repair_calls: int = 0
    repair_calls: int = 0
    acquisition_calls: int = 0
    verification_calls: int = 0
    other_inference_calls: int = 0
    generative_inference_calls: int = 0
    total_model_api_calls: int = 0
    bound_parameters: dict[str, Any] = Field(default_factory=dict)
    compatibility_state: str = "not_applicable"
    compatibility_reason: str | None = None
    fallback_triggered: bool = False
    cache_hit: bool | None = None
    retrieved_example_ids: list[str] = Field(default_factory=list)
    rag_context_tokens_est: int | None = None
    architecture_events: list[dict[str, Any]] = Field(default_factory=list)
    initial_plan_ms: float = 0.0
    initial_input_tokens: int | None = None
    initial_output_tokens: int | None = None
    repair_input_tokens: int | None = None
    repair_output_tokens: int | None = None
    binding_input_tokens: int | None = None
    binding_output_tokens: int | None = None
    embedding_input_tokens: int | None = None
    embedding_tokens_note: str | None = None
    input_tokens_total: int | None = None
    output_tokens_total: int | None = None
    initial_plan: ExecutionPlan | None = None
    initial_failure_category: FailureCategory = FailureCategory.NONE
    plan: ExecutionPlan | None = None
    execution_result: Any = None
    step_traces: list[ExecutionStepTrace] = Field(default_factory=list)
    scoring: ScoringRecord = Field(default_factory=ScoringRecord)
    timings: StageTimings = Field(default_factory=StageTimings)
    resource_block_id: str | None = None
    resources: ResourceMeasurement = Field(default_factory=ResourceMeasurement)
    unsupported_options: list[str] = Field(default_factory=list)


class RunManifest(StrictModel):
    """Top-level manifest for reproducibility and completeness auditing."""

    schema_version: str = SCHEMA_VERSION
    experiment_id: str
    run_id: str
    created_utc: datetime
    completed_utc: datetime | None = None
    status: Literal["running", "completed", "interrupted", "aborted_low_disk", "failed"] = "running"
    source_revision: str
    source_revision_full: str | None = None
    git_dirty: bool | None = None
    config_checksum: str
    benchmark_checksum: str
    inference_origin: InferenceOrigin
    model_tag: str
    model_digest: str | None = None
    scheduled_attempts: int
    completed_attempts: int = 0
    pending_attempts: int = 0
    config: ExperimentConfig


# --- Phase 4 Procedural Memory, Signatures, Binding & Verification Schemas ---


ConstantClass = Literal[
    "bindable_parameter",
    "structural_constant",
    "operation_defining_constant",
    "immutable_constraint",
]

CompatibilityState = Literal[
    "verified_compatible",
    "verified_incompatible",
    "insufficient_evidence",
    "ambiguous_parameters",
    "unsupported_requirements",
]


class SkillParameterSlot(StrictModel):
    """Typed parameter slot specification with explicit constant classification."""

    name: str
    slot_type: Literal[
        "artifact_ref",
        "column_name",
        "numeric_column_name",
        "scalar",
        "enum",
        "string",
        "integer",
        "number",
        "boolean",
        "string_list",
    ]
    role: str = "generic"
    constant_class: ConstantClass = "bindable_parameter"
    required: bool = True
    allowed_values: list[str] | None = None
    default_value: Any = None
    immutable_value: Any = None
    constraints: list[str] = Field(default_factory=list)


class OperationalSignature(StrictModel):
    """Structural operational signature independent of superficial instruction phrasing."""

    signature_id: str
    operation_family: str
    tool_sequence: list[str]
    input_artifact_kind: ArtifactKind
    required_column_count: int = 0
    required_numeric_count: int = 0
    parameter_roles: list[str] = Field(default_factory=list)
    output_type: DataEnvelopeType
    operational_constraints: dict[str, Any] = Field(default_factory=dict)


class SkillIR(StrictModel):
    """Declarative intermediate representation for generalized, contract-verified skills."""

    skill_id: str
    version: int = 1
    representation_version: str = SKILL_IR_VERSION
    executor_version: str = EXECUTOR_COMPAT_VERSION
    status: SkillStatus = SkillStatus.CANDIDATE
    signature: OperationalSignature
    operation_signature: str
    description: str
    canonical_instruction: str
    parameters: dict[str, SkillParameterSlot] = Field(default_factory=dict)
    input_artifact_kind: ArtifactKind
    required_column_roles: list[str] = Field(default_factory=list)
    numeric_column_roles: list[str] = Field(default_factory=list)
    output_type: DataEnvelopeType
    steps: list[PlanStep] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    postconditions: list[str] = Field(default_factory=list)
    tool_dependencies: list[str] = Field(default_factory=list)
    source_model_tag: str = ""
    source_model_digest: str | None = None
    source_regime: SkillBankOrigin = SkillBankOrigin.NATIVE
    provenance: dict[str, Any] = Field(default_factory=dict)
    verification_evidence: dict[str, Any] = Field(default_factory=dict)


class BindingResult(StrictModel):
    """Structured outcome returned by DeterministicBinder or SLMBinder."""

    success: bool
    method: BindingMode
    compatible: bool = True
    compatibility_state: Literal[
        "verified_compatible",
        "verified_incompatible",
        "insufficient_evidence",
        "ambiguous_parameters",
        "unsupported_requirements",
    ] = "verified_compatible"
    bound_params: dict[str, Any] = Field(default_factory=dict)
    unresolved_params: list[str] = Field(default_factory=list)
    ambiguous: bool = False
    reason: str = ""
    inference_calls: int = 0
    repair_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    raw_response: str | None = None


class RetrievalCandidate(StrictModel):
    """Candidate returned by hierarchical retrieval with stage diagnostics."""

    skill: SkillIR
    stage: Literal["exact", "structural", "semantic"]
    semantic_score: float | None = None
    structural_reason: str = ""


class SkillMemoryProtocol(Protocol):
    """Interface for Phase 4 persistent procedural memory."""

    def get_skill(self, skill_id: str, version: int | None = None) -> SkillIR | None: ...
    def list_active_skills(self) -> list[SkillIR]: ...
    def save_skill(self, skill: SkillIR) -> None: ...


class SkillRetrieverProtocol(Protocol):
    """Interface for Phase 4 hierarchical skill retrieval."""

    def retrieve(self, request: TaskRequest, memory: SkillMemoryProtocol) -> list[RetrievalCandidate]: ...


class CompatibilityVerifierProtocol(Protocol):
    """Interface for Phase 4 pre-execution operational compatibility checking."""

    def check(self, request: TaskRequest, skill: SkillIR) -> ValidationOutcome: ...


class AcquisitionLedgerEntry(StrictModel):
    """Canonical source trajectory ledger shared across B2, B3, B4, B5, and B6."""

    task_id: str
    instruction: str
    artifact_summary: InputArtifact
    model_tag: str
    model_digest: str | None = None
    initial_plan: ExecutionPlan | None = None
    final_plan: ExecutionPlan | None = None
    execution_outcome: ExecutionOutcome
    validation_outcome: ValidationOutcome
    oracle_correct: bool | None = None
    latency_ms: float = 0.0
    planning_calls: int = 0
    repair_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cpu_time_s: float | None = None
    ram_peak_mb: float | None = None
    vram_peak_mb: float | None = None
    gpu_energy_j: float | None = None
    created_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
