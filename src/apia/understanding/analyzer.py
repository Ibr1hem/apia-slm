"""Shared objective TaskUnderstanding, operational decomposition, and request-plan alignment checks."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any

from apia.contracts import (
    ArtifactKind,
    DataEnvelopeType,
    ExecutionPlan,
    FailureCategory,
    TaskRequest,
    ValidationOutcome,
)

_NON_COLUMN_WORDS: frozenset[str] = frozenset(
    {
        "all",
        "every",
        "each",
        "any",
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "values",
        "value",
        "rows",
        "row",
        "records",
        "record",
        "entries",
        "entry",
        "items",
        "item",
        "numbers",
        "number",
        "data",
        "dataset",
        "file",
        "table",
        "csv",
        "json",
        "text",
        "lines",
        "line",
        "words",
        "word",
        "characters",
        "character",
        "numeric",
        "column",
        "columns",
        "field",
        "fields",
        "metric",
        "metrics",
        "ascending",
        "descending",
        "top",
        "first",
        "total",
        "sum",
        "average",
        "mean",
        "median",
        "minimum",
        "maximum",
        "min",
        "max",
        "std",
        "count",
        "mapping",
        "dictionary",
        "group",
        "grouped",
        "ascendingly",
        "descendingly",
        "numerically",
        "lexically",
        "order",
        "sorted",
        "sort",
        "filtered",
        "filter",
        "resulting",
        "output",
        "return",
        "compute",
        "calculate",
        "find",
        "keep",
        "only",
    }
)


@dataclass(frozen=True)
class OperationRequirements:
    """Decomposed primary transformations, terminal outputs, and ordering dependencies."""

    primary_transforms: tuple[str, ...] = ()
    terminal_outputs: tuple[str, ...] = ()
    ordered_dependencies: tuple[tuple[str, str], ...] = ()
    evidence_sufficient: bool = True
    ambiguity_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskUnderstandingResult:
    """Objective metadata and pre-planning validity checks shared across baselines."""

    valid_for_execution: bool
    recommended_action: str = "proceed"  # "proceed" | "reject" | "clarify"
    failure_category: FailureCategory = FailureCategory.NONE
    reason: str | None = None
    explicit_requested_columns: list[str] = field(default_factory=list)
    explicit_metric_cues: list[str] = field(default_factory=list)
    explicit_sort_direction: str | None = None
    explicit_output_shape: str | None = None
    explicit_k: int | None = None
    explicit_json_paths: list[str] = field(default_factory=list)
    missing_entity_cues: list[str] = field(default_factory=list)
    ambiguous_target: bool = False
    ambiguity_reason: str | None = None
    operation_requirements: OperationRequirements = field(default_factory=OperationRequirements)


def _stem_or_token_in_instruction(col: str, low_inst: str) -> bool:
    c_low = col.lower()
    if re.search(rf"(?<![a-z0-9_]){re.escape(c_low)}(?![a-z0-9_])", low_inst):
        return True
    parts = [p for p in re.split(r"[_\-\s]+", c_low) if len(p) >= 3]
    if len(parts) == 1 and re.search(rf"\b{re.escape(parts[0])}s?\b", low_inst):
        return True
    return False


def extract_operation_requirements(
    instruction: str,
    artifact_kind: ArtifactKind,
    metric_cues: list[str],
    sort_dir: str | None,
    out_shape: str | None,
    explicit_k: int | None,
    json_paths: list[str],
) -> OperationRequirements:
    """Separate primary transformations from terminal output formatting and detect sequential ordering."""
    low = instruction.lower()
    op_positions: list[tuple[int, str]] = []
    terminals: list[str] = []
    notes: list[str] = []

    def _add_first_match(pat: str, op_name: str) -> None:
        m = re.search(pat, low)
        if m:
            op_positions.append((m.start(), op_name))

    if artifact_kind in {ArtifactKind.CSV, ArtifactKind.JSON}:
        _add_first_match(
            r"\b(?:filter|where|keep\s+only|keep\s+\w+\s*=|exclude)\b|\s(?:!=|>=|<=|>|<)\s|=",
            "filter",
        )
        _add_first_match(r"\b(?:normalize|normalise|minmax|zscore|z-score|standardize)\b", "normalize")
        if any(w in low for w in ("sort", "sorted", "rank", "ranked", "order by", "ascending", "descending")) or (
            sort_dir is not None and (out_shape == "record" or explicit_k is not None or "row" in low or "record" in low)
        ):
            _add_first_match(
                r"\b(?:sort|sorted|rank|ranked|order\s+by|ascending|descending|highest|lowest|largest|smallest|biggest|coldest)\b",
                "sort",
            )
        is_sort_phrase = any(w in low for w in ("sort ", "sorted ", "rank ", "ranked ", "order by"))
        if (
            any(w in low for w in ("grouped by", "group by", " per ", "for each "))
            or bool(re.search(r"\bgroup\b.{0,40}\bby\b", low))
            or (" by " in low and not is_sort_phrase and bool(metric_cues))
        ):
            _add_first_match(r"\b(?:grouped\s+by|group\s+by|group|per|for\s+each|by)\b", "group")
        non_sort_metrics = [m for m in metric_cues if not ("sort" in (x[1] for x in op_positions) and m in {"min", "max"})]
        if non_sort_metrics:
            _add_first_match(
                r"\b(?:sum|total|add\s+up|mean|average|median|standard\s+deviation|std|minimum|min|maximum|max|count)\b",
                "aggregate",
            )
        if artifact_kind == ArtifactKind.JSON:
            if "rows" in low or any(x[1] in {"group", "aggregate", "filter"} for x in op_positions):
                _add_first_match(r"\b(?:extract|from|load|read)\b", "json_to_rows")
            elif json_paths or any(w in low for w in ("extract", "read", "get", "lookup", "field")):
                _add_first_match(r"\b(?:extract|read|get|lookup|field)\b", "json_extract")

    if artifact_kind in {ArtifactKind.TXT, ArtifactKind.MD}:
        if any(w in low for w in ("line, word", "word, and character", "word count", "text stats", "statistics")):
            _add_first_match(r"\b(?:stats|statistics|word|character)\b", "text_stats")
        if any(w in low for w in ("key-value", "key value", "key:value", "extract keys")):
            _add_first_match(r"\b(?:key-value|key\s+value|key:value|extract\s+keys)\b", "text_extract_kv")
        if any(w in low for w in ("how many", "count", "number of")) and "lines containing" not in low and "text_stats" not in {x[1] for x in op_positions}:
            _add_first_match(r"\b(?:how\s+many|count|number\s+of)\b", "text_count")
        if any(w in low for w in ("find", "locate", "matching", "containing", "mentioning", "search")) and "text_count" not in {x[1] for x in op_positions}:
            _add_first_match(r"\b(?:find|locate|matching|containing|mentioning|search)\b", "text_search")

    # Separate terminal output formats & slicing roles
    if any(w in low for w in ("first record", "first row", "top single record", "coldest record")) or out_shape == "record":
        terminals.append("first_record")
    if explicit_k is not None and out_shape != "record":
        terminals.append("top_k")
    if out_shape == "mapping" or any(w in low for w in ("mapping", "dictionary", "lookup table")):
        terminals.append("mapping")
    if any(w in low for w in ("only columns", "select columns", "keep columns")):
        terminals.append("select_columns")

    op_positions.sort(key=lambda x: x[0])
    ordered_ops = tuple(dict.fromkeys(op for _pos, op in op_positions))

    # Extract explicit sequential dependencies only when sequential ordering markers appear
    deps: list[tuple[str, str]] = []
    if len(ordered_ops) >= 2 and re.search(r"\b(?:then|followed\s+by|after\s+that|next)\b", low):
        for a, b in itertools.pairwise(ordered_ops):
            deps.append((a, b))
    elif "after " in low and len(ordered_ops) >= 2:
        # Handle "X after Y" -> Y must happen before X
        m_after = re.search(r"\bafter\b", low)
        if m_after:
            split_pos = m_after.start()
            before_ops = [op for pos, op in op_positions if pos < split_pos]
            after_ops = [op for pos, op in op_positions if pos > split_pos]
            for ao in after_ops:
                for bo in before_ops:
                    if ao != bo:
                        deps.append((ao, bo))

    evidence_sufficient = len(ordered_ops) > 0
    if not evidence_sufficient:
        notes.append("No primary transformation signal extracted from phrasing")
    if "filter" in ordered_ops and "aggregate" in ordered_ops and ("aggregate", "filter") in deps:
        notes.append("Post-aggregation scalar filtering requested")

    return OperationRequirements(
        primary_transforms=ordered_ops,
        terminal_outputs=tuple(dict.fromkeys(terminals)),
        ordered_dependencies=tuple(dict.fromkeys(deps)),
        evidence_sufficient=evidence_sufficient,
        ambiguity_notes=tuple(notes),
    )


class TaskUnderstanding:
    """Lightweight objective request/artifact analyzer and plan alignment verifier."""

    @staticmethod
    def analyze(request: TaskRequest) -> TaskUnderstandingResult:
        art = request.artifact
        if art.metadata_error:
            return TaskUnderstandingResult(
                valid_for_execution=False,
                recommended_action="reject",
                failure_category=FailureCategory.INVALID_REQUEST,
                reason=f"Input artifact error: {art.metadata_error}",
            )
        if art.kind == ArtifactKind.UNKNOWN:
            return TaskUnderstandingResult(
                valid_for_execution=False,
                recommended_action="reject",
                failure_category=FailureCategory.UNSUPPORTED_OPERATION,
                reason=f"Unsupported artifact kind for file {art.filename!r}",
            )
        if art.kind == ArtifactKind.CSV and art.row_count == 0:
            return TaskUnderstandingResult(
                valid_for_execution=False,
                recommended_action="reject",
                failure_category=FailureCategory.EMPTY_INPUT,
                reason=f"CSV artifact {art.filename!r} contains zero data rows",
            )

        low = request.instruction.lower()
        schema_cols = [c.name for c in art.columns]
        schema_low_set = {c.lower() for c in schema_cols}
        matched_cols = [
            c for c in schema_cols if re.search(rf"(?<![a-z0-9_]){re.escape(c.lower())}(?![a-z0-9_])", low)
        ]

        metric_cues: list[str] = []
        for cue, canon in [
            ("sum", "sum"),
            ("total", "sum"),
            ("add up", "sum"),
            ("mean", "mean"),
            ("average", "mean"),
            ("median", "median"),
            ("standard deviation", "std"),
            ("std", "std"),
            ("minimum", "min"),
            ("min", "min"),
            ("lowest", "min"),
            ("coldest", "min"),
            ("maximum", "max"),
            ("max", "max"),
            ("highest", "max"),
            ("largest", "max"),
            ("count", "count"),
            ("how many", "count"),
        ]:
            if re.search(rf"(?<![a-z0-9_]){re.escape(cue)}(?![a-z0-9_])", low) and canon not in metric_cues:
                metric_cues.append(canon)

        sort_dir: str | None = None
        if any(w in low for w in ("descending", "highest", "largest", "biggest", "most")):
            sort_dir = "desc"
        elif any(w in low for w in ("ascending", "lowest", "smallest", "coldest", "least")):
            sort_dir = "asc"

        out_shape: str | None = None
        if any(w in low for w in ("mapping", "dictionary", "->")):
            out_shape = "mapping"
        elif any(w in low for w in ("first record", "first row", "top single record", "coldest record")):
            out_shape = "record"

        explicit_k: int | None = None
        m_k = re.search(r"\b(?:top|first)\s+(-?\d+)\b|\b(-?\d+)\s+(?:highest|lowest|top|largest|smallest)\b", low)
        if m_k:
            explicit_k = int(m_k.group(1) or m_k.group(2))
            if explicit_k <= 0:
                return TaskUnderstandingResult(
                    valid_for_execution=False,
                    recommended_action="reject",
                    failure_category=FailureCategory.INVALID_TOOL_ARGS,
                    reason=f"Invalid non-positive limit k={explicit_k} in instruction",
                    explicit_k=explicit_k,
                )

        m_dot = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+)\b", request.instruction)
        json_paths = [
            p
            for p in m_dot
            if not p.lower().endswith((".json", ".csv", ".txt", ".md"))
            and p.lower() != art.filename.lower()
        ]

        # Unsupported external / multi-table / statistical modeling / unsupported sequence operations
        if any(
            kw in low
            for kw in (
                "linear regression",
                "anova",
                "logistic regression",
                "k-means",
                "correlation",
                "clustering",
                "cluster analysis",
                "moving average",
                "bar chart",
                "scatter plot",
                "histogram",
                "plot ",
                "save as png",
                "shell grep",
                "bash script",
                "powershell",
                "upload ",
                "http post",
                "external server",
                "python script",
                "sql query",
                "sqlite database",
                "join across",
                "merge two csv",
                "formatted pdf",
            )
        ):
            return TaskUnderstandingResult(
                valid_for_execution=False,
                recommended_action="reject",
                failure_category=FailureCategory.UNSUPPORTED_OPERATION,
                reason="Requested operation (ML/plot/shell/network/SQL/join/PDF/script) is outside the deterministic tool registry",
            )

        missing_cues: list[str] = []
        if art.kind == ArtifactKind.CSV and schema_cols:
            for pat in (
                r"\bcolumn\s+['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?",
                r"\bfield\s+['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?",
                r"\b(?:grouped\s+by|group\s+by|per)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                r"\bsort\b.*?\bby\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                r"\b(?:sum|total|add up|mean|average|median|std|min|minimum|max|maximum)\s+(?:of\s+)?(?:the\s+)?(?:all\s+)?([A-Za-z_][A-Za-z0-9_]*)\b",
            ):
                for cand in re.findall(pat, request.instruction, flags=re.IGNORECASE):
                    c_low = cand.lower()
                    if (
                        c_low not in schema_low_set
                        and c_low not in _NON_COLUMN_WORDS
                        and c_low != art.filename.lower()
                        and not _any_stem_match(c_low, schema_cols)
                        and cand not in missing_cues
                    ):
                        missing_cues.append(cand)
        if art.kind == ArtifactKind.JSON and art.json_top_keys and json_paths:
            top_set = set(art.json_top_keys)
            for jp in json_paths:
                root = jp.split(".")[0]
                if root not in top_set and jp not in missing_cues:
                    missing_cues.append(jp)

        ambig = False
        ambig_reason: str | None = None
        if art.kind == ArtifactKind.CSV:
            num_cols = [c.name for c in art.columns if c.inferred_type == "numeric"]
            if len(matched_cols) == 0 and len(num_cols) >= 2 and re.search(
                r"\b(?:the|a|an|one)\s+(?:numeric|target|unknown|specified|unspecified)\s+(?:column|field)\b",
                low,
            ):
                ambig = True
                ambig_reason = f"Ambiguous target column across multiple numeric columns {num_cols}"
            elif len(matched_cols) >= 2 and any(
                re.search(rf"\b(?:either\s+)?{re.escape(a.lower())}\s+or\s+{re.escape(b.lower())}\b", low)
                for i, a in enumerate(matched_cols)
                for b in matched_cols[i + 1 :]
            ):
                ambig = True
                ambig_reason = f"Ambiguous alternative columns mentioned: {matched_cols}"
            elif " or " in low and len(metric_cues) > 1:
                ambig = True
                ambig_reason = f"Ambiguous alternative metrics requested: {metric_cues}"

        op_reqs = extract_operation_requirements(
            instruction=request.instruction,
            artifact_kind=art.kind,
            metric_cues=metric_cues,
            sort_dir=sort_dir,
            out_shape=out_shape,
            explicit_k=explicit_k,
            json_paths=json_paths,
        )

        return TaskUnderstandingResult(
            valid_for_execution=True,
            explicit_requested_columns=matched_cols,
            explicit_metric_cues=metric_cues,
            explicit_sort_direction=sort_dir,
            explicit_output_shape=out_shape,
            explicit_k=explicit_k,
            explicit_json_paths=json_paths,
            missing_entity_cues=missing_cues,
            ambiguous_target=ambig,
            ambiguity_reason=ambig_reason,
            operation_requirements=op_reqs,
        )

    @staticmethod
    def check_plan_alignment(
        plan: ExecutionPlan,
        request: TaskRequest,
        registry: dict[str, Any] | None = None,
    ) -> ValidationOutcome:
        """Shared guard preventing silent column/path substitution and obvious semantic/sequence contradictions."""
        if request.task_id == "acq_probe" or plan.action != "execute":
            return ValidationOutcome(valid=True)

        tu = TaskUnderstanding.analyze(request)
        if not tu.valid_for_execution:
            return ValidationOutcome(
                valid=False,
                failure_category=tu.failure_category,
                message=tu.reason or "Task request failed pre-execution understanding checks",
            )

        art = request.artifact
        col_map = {c.name: c for c in art.columns}
        low = request.instruction.lower()

        if tu.ambiguous_target:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.AMBIGUOUS_REQUEST,
                message=(
                    f"{tu.ambiguity_reason}; do not guess a column — use action='clarify' with steps=[]"
                ),
            )

        if tu.missing_entity_cues:
            return ValidationOutcome(
                valid=False,
                failure_category=(
                    FailureCategory.KEY_NOT_FOUND
                    if art.kind == ArtifactKind.JSON
                    else FailureCategory.COLUMN_NOT_FOUND
                ),
                message=(
                    f"Instruction references missing entity {tu.missing_entity_cues} absent from "
                    f"{art.filename}; do not substitute another column — use action='reject' with steps=[]"
                ),
            )

        tools_in_plan = [s.tool for s in plan.steps]
        reqs = tu.operation_requirements
        if "normalize" in reqs.primary_transforms and "normalize_column" not in tools_in_plan:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message="Instruction requires normalization ('normalize_column'), missing from plan",
            )
        if "filter" in reqs.primary_transforms and "filter_rows" not in tools_in_plan and art.kind in {ArtifactKind.CSV, ArtifactKind.JSON}:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message="Instruction requires filtering ('filter_rows'), missing from plan",
            )

        referenced_cols: list[tuple[str, bool]] = []
        group_metric_alias: str | None = None
        for idx, step in enumerate(plan.steps):
            t = step.tool
            args = step.args

            if t == "aggregate":
                val = str(args.get("value", ""))
                metric = str(args.get("metric", ""))
                if col_map:
                    referenced_cols.append((val, metric != "count"))
                if len(tu.explicit_metric_cues) == 1 and metric != tu.explicit_metric_cues[0]:
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                        message=f"Plan aggregate metric {metric!r} contradicts requested {tu.explicit_metric_cues[0]!r}",
                        step_index=idx,
                    )

            elif t == "group_aggregate":
                gb = str(args.get("group_by", ""))
                val = str(args.get("value", ""))
                metric = str(args.get("metric", ""))
                group_metric_alias = metric
                if col_map:
                    referenced_cols.append((gb, False))
                    referenced_cols.append((val, metric != "count"))
                if len(tu.explicit_metric_cues) == 1 and metric != tu.explicit_metric_cues[0]:
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                        message=f"Plan group_aggregate metric {metric!r} contradicts requested {tu.explicit_metric_cues[0]!r}",
                        step_index=idx,
                    )

            elif t == "filter_rows":
                fld = str(args.get("field", ""))
                op = str(args.get("op", ""))
                if col_map and group_metric_alias is None:
                    referenced_cols.append((fld, op in {"gt", "lt", "gte", "lte"}))

            elif t == "sort_rows":
                by = str(args.get("by", ""))
                is_num = bool(args.get("numeric", True))
                # Note: sorting after group_aggregate uses aggregated metric/group_by column name
                if col_map and (group_metric_alias is None or by not in {group_metric_alias, "count", "sum", "mean", "min", "max", "median", "std"}):
                    referenced_cols.append((by, is_num))
                if tu.explicit_sort_direction is not None:
                    plan_dir = "desc" if bool(args.get("descending", False)) else "asc"
                    if plan_dir != tu.explicit_sort_direction:
                        return ValidationOutcome(
                            valid=False,
                            failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                            message=f"Plan sort direction {plan_dir!r} contradicts requested {tu.explicit_sort_direction!r}",
                            step_index=idx,
                        )

            elif t == "normalize_column":
                fld = str(args.get("field", ""))
                if col_map:
                    referenced_cols.append((fld, True))

            elif t == "select_columns":
                cols_arg = args.get("columns", [])
                if col_map and isinstance(cols_arg, list) and group_metric_alias is None:
                    for c in cols_arg:
                        referenced_cols.append((str(c), False))

            elif t == "top_k" and tu.explicit_k is not None:
                has_first_after = any(s.tool == "first_record" for s in plan.steps[idx + 1 :])
                if not (has_first_after and args.get("k") == 1) and args.get("k") != tu.explicit_k:
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.INVALID_TOOL_ARGS,
                        message=f"Plan top_k k={args.get('k')!r} contradicts requested k={tu.explicit_k}",
                        step_index=idx,
                    )

            elif t in {"extract_json_path", "json_to_rows"}:
                p_arg = args.get("path") if t == "extract_json_path" else args.get("key_path")
                if isinstance(p_arg, str) and p_arg:
                    root = p_arg.split(".")[0]
                    if art.json_top_keys and root not in art.json_top_keys:
                        return ValidationOutcome(
                            valid=False,
                            failure_category=FailureCategory.KEY_NOT_FOUND,
                            message=f"JSON root key {root!r} not in artifact json_top_keys {art.json_top_keys}",
                            step_index=idx,
                        )
                    if tu.explicit_json_paths and p_arg not in tu.explicit_json_paths:
                        return ValidationOutcome(
                            valid=False,
                            failure_category=FailureCategory.KEY_NOT_FOUND,
                            message=f"Plan JSON path {p_arg!r} contradicts explicit path(s) {tu.explicit_json_paths}",
                            step_index=idx,
                        )

        for col_name, req_num in referenced_cols:
            if col_name not in col_map:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.COLUMN_NOT_FOUND,
                    message=f"Plan references column {col_name!r} absent from {art.filename} schema {list(col_map.keys())}",
                )
            if req_num and col_map[col_name].inferred_type != "numeric":
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.NON_NUMERIC_DATA,
                    message=f"Plan requires numeric column for {col_name!r}, got {col_map[col_name].inferred_type!r}",
                )
            if not _stem_or_token_in_instruction(col_name, low) and tu.explicit_requested_columns:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.COLUMN_NOT_FOUND,
                    message=(
                        f"Plan uses unmentioned column {col_name!r} instead of explicitly named columns "
                        f"{tu.explicit_requested_columns}; do not silently substitute columns"
                    ),
                )

        if registry and plan.steps:
            last_tool = plan.steps[-1].tool
            reg_last = registry.get(last_tool)
            if reg_last is not None:
                out_t = reg_last.definition.output_type
                if tu.explicit_output_shape == "mapping" and out_t != DataEnvelopeType.MAPPING and last_tool != "extract_json_path":
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.TYPE_MISMATCH,
                        message=f"Request requires mapping output, but final step {last_tool!r} outputs {out_t.value}",
                        step_index=len(plan.steps) - 1,
                    )
                if tu.explicit_output_shape == "record" and out_t != DataEnvelopeType.RECORD:
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.TYPE_MISMATCH,
                        message=f"Request requires single record output, but final step {last_tool!r} outputs {out_t.value}",
                        step_index=len(plan.steps) - 1,
                    )

        return ValidationOutcome(valid=True)


def _any_stem_match(cand_low: str, schema_cols: list[str]) -> bool:
    for sc in schema_cols:
        s_low = sc.lower()
        if cand_low == s_low or (len(cand_low) >= 3 and (s_low.startswith(cand_low[:3]) or cand_low.startswith(s_low[:3]))):
            return True
    return False
