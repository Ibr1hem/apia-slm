"""SkillSynthesizer: transforms verified fresh plans into generalized, typed SkillIR candidates."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from apia.contracts import (
    ArtifactKind,
    ExecutionOutcome,
    ExecutionPlan,
    OperationalSignature,
    PlanStep,
    SkillBankOrigin,
    SkillIR,
    SkillParameterSlot,
    SkillStatus,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import PlanValidator


def _classify_operation_family(tools: list[str], kind: ArtifactKind) -> str:
    if tools == ["read_csv", "aggregate"]:
        return "csv_aggregate"
    if tools == ["read_csv", "filter_rows", "aggregate"]:
        return "csv_filter_aggregate"
    if tools == ["read_csv", "group_aggregate", "records_to_mapping"]:
        return "csv_group_mapping"
    if tools == ["read_csv", "filter_rows", "group_aggregate", "records_to_mapping"]:
        return "csv_filter_group_mapping"
    if tools in (["read_csv", "sort_rows", "first_record"], ["read_csv", "sort_rows", "top_k", "first_record"]):
        return "csv_sort_first"
    if tools in (["read_csv", "filter_rows", "sort_rows", "first_record"], ["read_csv", "filter_rows", "sort_rows", "top_k", "first_record"]):
        return "csv_filter_sort_first"
    if tools in (["read_csv", "sort_rows", "top_k"], ["read_csv", "sort_rows", "select_columns", "top_k"]):
        return "csv_sort_top_k"
    if tools in (["read_csv", "normalize_column", "first_record"], ["read_csv", "normalize_column", "top_k", "first_record"]):
        return "csv_normalize_first"
    if tools in (["read_csv", "filter_rows", "normalize_column", "first_record"], ["read_csv", "filter_rows", "normalize_column", "top_k", "first_record"]):
        return "csv_filter_normalize_first"
    if tools in (["read_csv", "group_aggregate", "sort_rows", "first_record"], ["read_csv", "group_aggregate", "sort_rows", "top_k", "first_record"]):
        return "csv_group_sort_first"
    if tools in (["read_csv", "filter_rows", "group_aggregate", "sort_rows", "first_record"], ["read_csv", "filter_rows", "group_aggregate", "sort_rows", "top_k", "first_record"]):
        return "csv_filter_group_sort_first"
    if tools == ["read_json", "extract_json_path"]:
        return "json_extract_path"
    if tools == ["read_json", "json_to_rows", "aggregate"]:
        return "json_rows_aggregate"
    if tools == ["read_json", "json_to_rows", "filter_rows", "aggregate"]:
        return "json_rows_filter_aggregate"
    if tools == ["read_json", "json_to_rows", "group_aggregate", "records_to_mapping"]:
        return "json_rows_group_mapping"
    if tools == ["read_json", "json_to_rows", "filter_rows", "group_aggregate", "records_to_mapping"]:
        return "json_rows_filter_group_mapping"
    if tools in (["read_text", "search_text"], ["read_text", "split_lines", "search_text"]):
        return "txt_search"
    if tools in (["read_text", "count_matches"], ["read_text", "split_lines", "count_matches"]):
        return "txt_count"
    if tools in (["read_text", "extract_key_values"], ["read_text", "split_lines", "extract_key_values"]):
        return "txt_extract_kv"
    if tools == ["read_text", "text_stats"]:
        return "txt_stats"
    return f"{kind.value}_pipeline_{'_'.join(tools[:3])}"


def instantiate_skill_plan(skill: SkillIR, bound_params: dict[str, Any]) -> ExecutionPlan:
    """Substitute $slot placeholders in skill.steps with concrete bound values."""
    concrete_steps: list[PlanStep] = []
    for step in skill.steps:
        new_args: dict[str, Any] = {}
        for k, v in step.args.items():
            if isinstance(v, str) and v.startswith("$"):
                slot_name = v[1:]
                if slot_name not in bound_params:
                    raise KeyError(f"Missing binding for parameter slot ${slot_name}")
                new_args[k] = bound_params[slot_name]
            else:
                new_args[k] = v
        concrete_steps.append(PlanStep(tool=step.tool, args=new_args))
    return ExecutionPlan(action="execute", steps=concrete_steps)


class SkillSynthesizer:
    """Converts validated successful fresh plans into parameterized SkillIR candidates."""

    def __init__(self, validator: PlanValidator) -> None:
        self.validator = validator

    def synthesize(
        self,
        request: TaskRequest,
        plan: ExecutionPlan,
        outcome: ExecutionOutcome,
        source_model_tag: str,
        source_model_digest: str | None = None,
        source_run_id: str | None = None,
        source_regime: SkillBankOrigin = SkillBankOrigin.NATIVE,
    ) -> tuple[SkillIR | None, str]:
        """Attempt to synthesize a typed SkillIR candidate from a fresh trajectory."""
        if plan.action != "execute" or not plan.steps:
            return None, "Cannot synthesize skill from non-execute or empty plan"
        if outcome.status != TerminalStatus.COMPLETED or outcome.output_type is None:
            return None, f"Cannot synthesize skill from non-completed outcome ({outcome.status.value})"

        val = self.validator.validate(plan, request)
        if not val.valid:
            return None, f"Plan failed validation: {val.message}"

        tools = [s.tool for s in plan.steps]
        kind = request.artifact.kind
        op_family = _classify_operation_family(tools, kind)

        params: dict[str, SkillParameterSlot] = {}
        param_steps: list[PlanStep] = []
        constraints: dict[str, Any] = {"has_filter": False}
        required_col_roles: list[str] = []
        numeric_col_roles: list[str] = []
        preconditions: list[str] = [f"len(steps) <= {self.validator.max_steps}"]
        postconditions: list[str] = [f"output_type == '{outcome.output_type.value}'"]

        # Map column roles cleanly so distinct steps can share or constrain columns
        for _idx, step in enumerate(plan.steps):
            t = step.tool
            args = dict(step.args)
            new_args: dict[str, Any] = {}

            if t in {"read_csv", "read_json", "read_text"}:
                params["file"] = SkillParameterSlot(
                    name="file",
                    slot_type="artifact_ref",
                    role="artifact_ref",
                    constant_class="bindable_parameter",
                    constraints=["matches_request_artifact"],
                )
                new_args["file"] = "$file"

            elif t == "filter_rows":
                constraints["has_filter"] = True
                constraints["filter_op_locked"] = str(args["op"])
                params["filter_field"] = SkillParameterSlot(
                    name="filter_field",
                    slot_type="numeric_column_name" if args["op"] in {"gt", "lt", "gte", "lte"} else "column_name",
                    role="filter_field",
                    constant_class="bindable_parameter",
                    constraints=["in_schema"],
                )
                params["filter_value"] = SkillParameterSlot(
                    name="filter_value",
                    slot_type="scalar",
                    role="filter_value",
                    constant_class="bindable_parameter",
                )
                required_col_roles.append("filter_field")
                if args["op"] in {"gt", "lt", "gte", "lte"}:
                    numeric_col_roles.append("filter_field")
                new_args["field"] = "$filter_field"
                new_args["op"] = str(args["op"])  # operation-defining constant
                new_args["value"] = "$filter_value"
                if "null_policy" in args:
                    new_args["null_policy"] = str(args["null_policy"])

            elif t == "select_columns":
                params["columns"] = SkillParameterSlot(
                    name="columns",
                    slot_type="string_list",
                    role="select_columns",
                    constant_class="bindable_parameter",
                    constraints=["all_in_schema"],
                )
                new_args["columns"] = "$columns"

            elif t == "sort_rows":
                desc = bool(args.get("descending", False))
                is_num = bool(args.get("numeric", True))
                constraints["sort_direction_locked"] = "desc" if desc else "asc"
                constraints["sort_numeric_locked"] = is_num
                # When sorting rows produced by group_aggregate, sort_by is the aggregated metric column constant
                if "metric_locked" in constraints and str(args.get("by", "")) == constraints["metric_locked"]:
                    new_args["by"] = constraints["metric_locked"]
                    new_args["descending"] = desc
                    new_args["numeric"] = is_num
                else:
                    params["sort_by"] = SkillParameterSlot(
                        name="sort_by",
                        slot_type="numeric_column_name" if is_num else "column_name",
                        role="sort_by",
                        constant_class="bindable_parameter",
                        constraints=["in_schema"],
                    )
                    required_col_roles.append("sort_by")
                    if is_num:
                        numeric_col_roles.append("sort_by")
                    new_args["by"] = "$sort_by"
                    new_args["descending"] = desc  # operation-defining constant!
                    new_args["numeric"] = is_num   # immutable constraint!
                if "null_position" in args:
                    new_args["null_position"] = str(args["null_position"])

            elif t == "top_k":
                if int(args["k"]) == 1 and "first_record" in tools:
                    new_args["k"] = 1  # structural constant feeding first_record
                else:
                    params["k"] = SkillParameterSlot(
                        name="k",
                        slot_type="integer",
                        role="top_k",
                        constant_class="bindable_parameter",
                        constraints=["positive_int"],
                    )
                    new_args["k"] = "$k"

            elif t == "aggregate":
                metric = str(args["metric"])
                constraints["metric_locked"] = metric
                slot_type = "column_name" if metric == "count" else "numeric_column_name"
                params["value_col"] = SkillParameterSlot(
                    name="value_col",
                    slot_type=slot_type,
                    role="value_col",
                    constant_class="bindable_parameter",
                    constraints=["in_schema"] + (["numeric_col"] if metric != "count" else []),
                )
                required_col_roles.append("value_col")
                if metric != "count":
                    numeric_col_roles.append("value_col")
                new_args["value"] = "$value_col"
                new_args["metric"] = metric  # operation-defining constant!
                if "null_policy" in args:
                    new_args["null_policy"] = str(args["null_policy"])
                postconditions.append("all_finite_numbers")

            elif t == "group_aggregate":
                metric = str(args["metric"])
                constraints["metric_locked"] = metric
                params["group_by"] = SkillParameterSlot(
                    name="group_by",
                    slot_type="column_name",
                    role="group_by",
                    constant_class="bindable_parameter",
                    constraints=["in_schema"],
                )
                slot_type = "column_name" if metric == "count" else "numeric_column_name"
                params["value_col"] = SkillParameterSlot(
                    name="value_col",
                    slot_type=slot_type,
                    role="value_col",
                    constant_class="bindable_parameter",
                    constraints=["in_schema"] + (["numeric_col"] if metric != "count" else []),
                )
                required_col_roles.extend(["group_by", "value_col"])
                if metric != "count":
                    numeric_col_roles.append("value_col")
                preconditions.append("group_by != value_col")
                new_args["group_by"] = "$group_by"
                new_args["value"] = "$value_col"
                new_args["metric"] = metric  # operation-defining constant
                if "null_policy" in args:
                    new_args["null_policy"] = str(args["null_policy"])
                postconditions.append("all_finite_numbers")

            elif t == "records_to_mapping":
                if "group_by" in params and "metric_locked" in constraints:
                    new_args["key"] = "$group_by"
                    new_args["value"] = constraints["metric_locked"]
                else:
                    return None, "records_to_mapping without preceding group_aggregate cannot be safely parameterized"

            elif t == "normalize_column":
                method = str(args.get("method", "minmax"))
                constraints["normalize_method_locked"] = method
                params["field"] = SkillParameterSlot(
                    name="field",
                    slot_type="numeric_column_name",
                    role="normalize_field",
                    constant_class="bindable_parameter",
                    constraints=["in_schema", "numeric_col"],
                )
                required_col_roles.append("field")
                numeric_col_roles.append("field")
                new_args["field"] = "$field"
                new_args["method"] = method  # operation-defining constant

            elif t == "extract_json_path":
                params["json_path"] = SkillParameterSlot(
                    name="json_path",
                    slot_type="string",
                    role="json_path",
                    constant_class="bindable_parameter",
                    constraints=["non_empty"],
                )
                new_args["path"] = "$json_path"

            elif t == "json_to_rows":
                kp = args.get("key_path")
                if kp:
                    params["key_path"] = SkillParameterSlot(
                        name="key_path",
                        slot_type="string",
                        role="json_path",
                        constant_class="bindable_parameter",
                        constraints=["non_empty"],
                    )
                    new_args["key_path"] = "$key_path"

            elif t in {"search_text", "count_matches"}:
                cs = bool(args.get("case_sensitive", False))
                constraints["case_sensitive_locked"] = cs
                params["query"] = SkillParameterSlot(
                    name="query",
                    slot_type="string",
                    role="text_query",
                    constant_class="bindable_parameter",
                    constraints=["non_empty"],
                )
                new_args["query"] = "$query"
                new_args["case_sensitive"] = cs  # operation-defining constant!

            elif t == "extract_key_values":
                new_args["delimiter"] = str(args.get("delimiter", ":"))

            else:
                # Zero-arg tools (first_record, text_stats, split_lines)
                new_args = dict(args)

            param_steps.append(PlanStep(tool=t, args=new_args))

        # Deduplicate column role lists preserving order
        req_cols = list(dict.fromkeys(required_col_roles))
        num_cols = list(dict.fromkeys(numeric_col_roles))

        # Compute deterministic signature ID
        sig_core = {
            "op_family": op_family,
            "tools": tools,
            "kind": kind.value,
            "output_type": outcome.output_type.value,
            "constraints": constraints,
            "roles": sorted(params.keys()),
        }
        sig_id = hashlib.sha256(json.dumps(sig_core, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        skill_id = f"sk_{op_family}_{sig_id[:8]}"

        signature = OperationalSignature(
            signature_id=sig_id,
            operation_family=op_family,
            tool_sequence=tools,
            input_artifact_kind=kind,
            required_column_count=len(req_cols),
            required_numeric_count=len(num_cols),
            parameter_roles=sorted(params.keys()),
            output_type=outcome.output_type,
            operational_constraints=constraints,
        )

        skill = SkillIR(
            skill_id=skill_id,
            version=1,
            status=SkillStatus.CANDIDATE,
            signature=signature,
            operation_signature=f"{op_family}: {' -> '.join(tools)}",
            description=f"Parameterized {op_family} workflow ({' -> '.join(tools)})",
            canonical_instruction=request.instruction,
            parameters=params,
            input_artifact_kind=kind,
            required_column_roles=req_cols,
            numeric_column_roles=num_cols,
            output_type=outcome.output_type,
            steps=param_steps,
            preconditions=preconditions,
            postconditions=postconditions,
            tool_dependencies=list(dict.fromkeys(tools)),
            source_model_tag=source_model_tag,
            source_model_digest=source_model_digest,
            source_regime=source_regime,
            provenance={
                "source_run_id": source_run_id,
                "source_task_id": request.task_id,
                "source_artifact": request.artifact.filename,
                "source_artifact_sha256": request.artifact.sha256,
            },
        )
        return skill, "synthesized_candidate"


def audit_skill_families() -> list[dict[str, Any]]:
    """Explicit generalization audit of all supported parameterized skill families (Phase 5 Sec 4.3)."""
    return [
        {
            "operation_family": "csv_aggregate",
            "tool_sequence": ["read_csv", "aggregate"],
            "bindable_parameters": ["file", "value_col"],
            "operation_defining_constants": ["metric (sum|mean|median|min|max|std|count)"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == False"],
            "structural_constants": [],
            "supported_parameter_domains": {"value_col": "numeric CSV column (or any column when metric=='count')"},
            "unsupported_parameter_domains": {"value_col": "missing column or non-numeric column for numeric metrics"},
            "semantic_invariant": "Linearity/scaling/permutation probes are metric-specific; changing metric requires separate skill",
        },
        {
            "operation_family": "csv_filter_aggregate",
            "tool_sequence": ["read_csv", "filter_rows", "aggregate"],
            "bindable_parameters": ["file", "filter_field", "filter_value", "value_col"],
            "operation_defining_constants": ["op (eq|neq|gt|lt|gte|lte|contains)", "metric"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == True"],
            "structural_constants": ["null_policy"],
            "supported_parameter_domains": {"filter_field": "schema column", "value_col": "numeric schema column"},
            "unsupported_parameter_domains": {"op_or_metric_change": "rejected as structural incompatibility"},
            "semantic_invariant": "Filter operator polarity and aggregate metric define transformation semantics",
        },
        {
            "operation_family": "csv_group_mapping",
            "tool_sequence": ["read_csv", "group_aggregate", "records_to_mapping"],
            "bindable_parameters": ["file", "group_by", "value_col"],
            "operation_defining_constants": ["metric"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == False", "group_by != value_col"],
            "structural_constants": ["records_to_mapping.key=$group_by", "records_to_mapping.value=metric"],
            "supported_parameter_domains": {"group_by": "schema column", "value_col": "numeric schema column"},
            "unsupported_parameter_domains": {"single_column_csv": "cannot satisfy distinct group_by and value_col"},
            "semantic_invariant": "Outputs MAPPING; metric change rejected as incompatible",
        },
        {
            "operation_family": "csv_filter_group_mapping",
            "tool_sequence": ["read_csv", "filter_rows", "group_aggregate", "records_to_mapping"],
            "bindable_parameters": ["file", "filter_field", "filter_value", "group_by", "value_col"],
            "operation_defining_constants": ["op", "metric"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == True", "group_by != value_col"],
            "structural_constants": ["records_to_mapping.key=$group_by", "records_to_mapping.value=metric"],
            "supported_parameter_domains": {"filter_field": "schema column", "group_by": "schema column", "value_col": "numeric column"},
            "unsupported_parameter_domains": {"ungrouped_or_unfiltered_requests": "rejected as structural incompatibility"},
            "semantic_invariant": "Must preserve filter polarity, group aggregation metric, and MAPPING output shape",
        },
        {
            "operation_family": "csv_sort_first",
            "tool_sequence": ["read_csv", "sort_rows", "first_record"],
            "bindable_parameters": ["file", "sort_by"],
            "operation_defining_constants": ["descending (True|False)"],
            "immutable_constraints": ["artifact_kind == csv", "numeric (True|False)"],
            "structural_constants": ["top_k=1 when present before first_record"],
            "supported_parameter_domains": {"sort_by": "numeric column when numeric=True else any schema column"},
            "unsupported_parameter_domains": {"opposite_sort_direction": "rejected as incompatible", "top_k_list_request": "rejected output_shape mismatch"},
            "semantic_invariant": "Reversing sort direction flips extremum semantics",
        },
        {
            "operation_family": "csv_filter_sort_first",
            "tool_sequence": ["read_csv", "filter_rows", "sort_rows", "first_record"],
            "bindable_parameters": ["file", "filter_field", "filter_value", "sort_by"],
            "operation_defining_constants": ["op", "descending"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == True", "numeric"],
            "structural_constants": ["top_k=1 when present"],
            "supported_parameter_domains": {"filter_field": "schema column", "sort_by": "numeric column"},
            "unsupported_parameter_domains": {"direction_or_filter_mismatch": "rejected as incompatible"},
            "semantic_invariant": "Filter + extremum direction preserved",
        },
        {
            "operation_family": "csv_sort_top_k",
            "tool_sequence": ["read_csv", "sort_rows", "top_k"],
            "bindable_parameters": ["file", "sort_by", "k"],
            "operation_defining_constants": ["descending"],
            "immutable_constraints": ["artifact_kind == csv", "numeric", "k >= 1"],
            "structural_constants": [],
            "supported_parameter_domains": {"sort_by": "numeric column", "k": "integer >= 1"},
            "unsupported_parameter_domains": {"k <= 0": "rejected invalid arg", "opposite_direction": "rejected"},
            "semantic_invariant": "Sort order locked; top-k result limit k is safely bindable across k>=1",
        },
        {
            "operation_family": "csv_normalize_first",
            "tool_sequence": ["read_csv", "normalize_column", "first_record"],
            "bindable_parameters": ["file", "field"],
            "operation_defining_constants": ["method (minmax|zscore)"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == False"],
            "structural_constants": [],
            "supported_parameter_domains": {"field": "numeric column with variance"},
            "unsupported_parameter_domains": {"changed_normalization_method": "rejected"},
            "semantic_invariant": "Method defines output range and invariance check",
        },
        {
            "operation_family": "csv_filter_normalize_first",
            "tool_sequence": ["read_csv", "filter_rows", "normalize_column", "first_record"],
            "bindable_parameters": ["file", "filter_field", "filter_value", "field"],
            "operation_defining_constants": ["op", "method (minmax|zscore)"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == True", "numeric column with variance"],
            "structural_constants": [],
            "supported_parameter_domains": {"filter_field": "schema column", "field": "numeric column with variance"},
            "unsupported_parameter_domains": {"changed_filter_op_or_norm_method": "rejected"},
            "semantic_invariant": "Filter precedes normalization over subset rows before returning first record",
        },
        {
            "operation_family": "csv_group_sort_first",
            "tool_sequence": ["read_csv", "group_aggregate", "sort_rows", "first_record"],
            "bindable_parameters": ["file", "group_by", "value_col"],
            "operation_defining_constants": ["metric", "descending"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == False"],
            "structural_constants": ["sort_rows.by == metric"],
            "supported_parameter_domains": {"group_by": "categorical column", "value_col": "numeric column"},
            "unsupported_parameter_domains": {"metric_or_sort_direction_mismatch": "rejected"},
            "semantic_invariant": "Groups then orders aggregated summary rows by metric before returning extremum",
        },
        {
            "operation_family": "csv_filter_group_sort_first",
            "tool_sequence": ["read_csv", "filter_rows", "group_aggregate", "sort_rows", "first_record"],
            "bindable_parameters": ["file", "filter_field", "filter_value", "group_by", "value_col"],
            "operation_defining_constants": ["op", "metric", "descending"],
            "immutable_constraints": ["artifact_kind == csv", "has_filter == True"],
            "structural_constants": ["sort_rows.by == metric"],
            "supported_parameter_domains": {"filter_field": "schema column", "group_by": "categorical column", "value_col": "numeric column"},
            "unsupported_parameter_domains": {"op_or_metric_or_sort_direction_mismatch": "rejected"},
            "semantic_invariant": "Filters then groups and orders aggregated summary rows by metric before returning extremum",
        },
        {
            "operation_family": "json_extract_path",
            "tool_sequence": ["read_json", "extract_json_path"],
            "bindable_parameters": ["file", "json_path"],
            "operation_defining_constants": [],
            "immutable_constraints": ["artifact_kind == json"],
            "structural_constants": [],
            "supported_parameter_domains": {"json_path": "non-empty dotted path rooted in json_top_keys"},
            "unsupported_parameter_domains": {"missing_root_or_nested_key": "rejected"},
            "semantic_invariant": "Direct JSON path lookup",
        },
        {
            "operation_family": "json_rows_group_mapping",
            "tool_sequence": ["read_json", "json_to_rows", "group_aggregate", "records_to_mapping"],
            "bindable_parameters": ["file", "key_path", "group_by", "value_col"],
            "operation_defining_constants": ["metric"],
            "immutable_constraints": ["artifact_kind == json", "has_filter == False"],
            "structural_constants": ["records_to_mapping.key=$group_by", "records_to_mapping.value=metric"],
            "supported_parameter_domains": {"key_path": "list-of-dicts JSON path"},
            "unsupported_parameter_domains": {"missing_json_root_or_incompatible_metric": "rejected"},
            "semantic_invariant": "Extracts JSON object list then runs grouped mapping aggregation",
        },
        {
            "operation_family": "txt_search",
            "tool_sequence": ["read_text", "search_text"],
            "bindable_parameters": ["file", "query"],
            "operation_defining_constants": ["case_sensitive (True|False)"],
            "immutable_constraints": ["artifact_kind in {txt, md}"],
            "structural_constants": ["split_lines when present"],
            "supported_parameter_domains": {"query": "non-empty search token or quoted substring"},
            "unsupported_parameter_domains": {"empty_query_or_case_polarity_conflict_or_count_stats_intent": "rejected"},
            "semantic_invariant": "Returns matching lines list; case sensitivity locked",
        },
        {
            "operation_family": "txt_count",
            "tool_sequence": ["read_text", "count_matches"],
            "bindable_parameters": ["file", "query"],
            "operation_defining_constants": ["case_sensitive (True|False)"],
            "immutable_constraints": ["artifact_kind in {txt, md}"],
            "structural_constants": ["split_lines when present"],
            "supported_parameter_domains": {"query": "non-empty pattern"},
            "unsupported_parameter_domains": {"line_list_or_stats_intent_or_case_conflict": "rejected"},
            "semantic_invariant": "Returns {'count': int} mapping; case sensitivity locked",
        },
    ]
