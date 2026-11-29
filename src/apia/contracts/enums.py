"""Enumerations and taxonomy definitions for APIA-SLM."""

from __future__ import annotations

from enum import StrEnum


class ExperimentalMode(StrEnum):
    """Supported execution baselines and experimental modes."""

    B0_DETERMINISTIC = "b0_deterministic"
    B1_FRESH = "b1_fresh"
    B2_EXACT_STRICT = "b2_exact_strict"
    B2_EXACT_FALLBACK = "b2_exact_fallback"
    B3_SEMANTIC_STRICT = "b3_semantic_strict"
    B3_SEMANTIC_FALLBACK = "b3_semantic_fallback"
    B4_RAG_GUIDANCE = "b4_rag_guidance"
    B5_STRUCTURAL = "b5_structural"
    B6_APIA_SLM = "b6_apia_slm"


class ExecutionRegime(StrEnum):
    """Procedural memory lifecycle regimes."""

    NONE = "none"
    FROZEN_MEMORY = "frozen_memory"
    ONLINE_ACQUISITION = "online_acquisition"


class BindingMode(StrEnum):
    """Parameter-binding mode for Phase 4+ retrieval reuse."""

    NONE = "none"
    DETERMINISTIC = "deterministic"
    SLM_ASSISTED = "slm_assisted"
    HYBRID = "hybrid"


class SkillBankOrigin(StrEnum):
    """Distinguishes native model acquisition from shared reference skill banks."""

    NATIVE = "native"
    SHARED_REFERENCE = "shared_reference"


class InferenceOrigin(StrEnum):
    """Distinguishes real local Ollama inference from deterministic mock adapters."""

    REAL_OLLAMA = "real_ollama"
    MOCK = "mock"
    DETERMINISTIC_NO_LLM = "deterministic_no_llm"


class ArtifactKind(StrEnum):
    """Supported workspace input artifact types."""

    CSV = "csv"
    JSON = "json"
    TXT = "txt"
    MD = "md"
    UNKNOWN = "unknown"


class DataEnvelopeType(StrEnum):
    """Runtime data types passed between sequential pipeline steps."""

    ROWS = "rows"
    RECORD = "record"
    MAPPING = "mapping"
    SCALAR = "scalar"
    TEXT = "text"
    LIST_STR = "list_str"
    JSON_OBJ = "json_obj"


class TerminalStatus(StrEnum):
    """Explicit terminal outcome for every scheduled attempt."""

    COMPLETED = "completed"
    REJECTED_APPROPRIATELY = "rejected_appropriately"
    CLARIFIED = "clarified"
    FAILED_UNDERSTANDING = "failed_understanding"
    FAILED_VALIDATION = "failed_validation"
    FAILED_EXECUTION = "failed_execution"
    FAILED_CACHE_MISS = "failed_cache_miss"
    FAILED_INFERENCE = "failed_inference"
    TIMEOUT = "timeout"
    INFRA_ERROR = "infra_error"
    CANCELLED = "cancelled"


class FailureCategory(StrEnum):
    """Structured failure classification codes."""

    NONE = "none"
    INVALID_JSON = "invalid_json"
    SCHEMA_VALIDATION_ERROR = "schema_validation_error"
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_TOOL_ARGS = "invalid_tool_args"
    TYPE_MISMATCH = "type_mismatch"
    PLAN_LENGTH_EXCEEDED = "plan_length_exceeded"
    CONTEXT_OVERFLOW = "context_overflow"
    COLUMN_NOT_FOUND = "column_not_found"
    KEY_NOT_FOUND = "key_not_found"
    EMPTY_INPUT = "empty_input"
    NON_NUMERIC_DATA = "non_numeric_data"
    WORKSPACE_VIOLATION = "workspace_violation"
    INPUT_LIMIT_EXCEEDED = "input_limit_exceeded"
    OUTPUT_LIMIT_EXCEEDED = "output_limit_exceeded"
    AMBIGUOUS_REQUEST = "ambiguous_request"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    INVALID_REQUEST = "invalid_request"
    CACHE_MISS = "cache_miss"
    SKILL_INCOMPATIBLE = "skill_incompatible"
    MODEL_UNAVAILABLE = "model_unavailable"
    MODEL_TIMEOUT = "model_timeout"
    UNSUPPORTED_OPTION = "unsupported_option"
    EXECUTION_TIMEOUT = "execution_timeout"
    LOW_DISK_ABORT = "low_disk_abort"
    INTERNAL_ERROR = "internal_error"


class SkillStatus(StrEnum):
    """Lifecycle status for future procedural memory skills (Phase 4)."""

    CANDIDATE = "candidate"
    VERIFIED = "verified"
    QUARANTINED = "quarantined"
    REJECTED = "rejected"
    ARCHIVED = "archived"


class EnergyMethod(StrEnum):
    """Method used to determine GPU energy."""

    NVML_CUMULATIVE_COUNTER = "nvml_cumulative_counter"
    NVML_POWER_INTEGRATION = "nvml_power_integration"
    UNAVAILABLE = "unavailable"


class MonitoringScope(StrEnum):
    """Granularity of a resource/energy measurement."""

    TASK = "task"
    BLOCK = "block"
    UNAVAILABLE = "unavailable"
