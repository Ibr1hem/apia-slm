"""Independent reference oracle using pandas and Python stdlib (never imports apia.executor)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from apia.contracts import ExecutionPlan, FailureCategory, ScoringRecord, TerminalStatus
from benchmark.schema import BenchmarkTask


def compute_reference_output(fixture_path: Path, operation: str, params: dict[str, Any]) -> Any:
    """Compute reference task output independently of candidate executor tools."""
    if operation == "csv_filter_group_mapping":
        df = pd.read_csv(fixture_path, encoding="utf-8-sig")
        if "filter_field" in params:
            op = params.get("filter_op", "eq")
            col = params["filter_field"]
            if op == "eq":
                df = df[df[col].astype(str).str.strip() == str(params["filter_value"]).strip()]
            elif op == "neq":
                df = df[df[col].astype(str).str.strip() != str(params["filter_value"]).strip()]
            elif op == "gt":
                df = df[pd.to_numeric(df[col], errors="coerce") > float(params["filter_value"])]
        val_col = params["value_col"]
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[params["group_col"], val_col])
        grouped = df.groupby(params["group_col"], dropna=True)[val_col]
        metric = params["metric"]
        agg_s = getattr(grouped, metric)() if metric != "std" else grouped.std(ddof=1)
        return {str(k): round(float(v), 10) for k, v in sorted(agg_s.items(), key=lambda kv: str(kv[0]))}

    if operation == "csv_aggregate":
        df = pd.read_csv(fixture_path, encoding="utf-8-sig")
        if "filter_field" in params:
            op = params.get("filter_op", "eq")
            col = params["filter_field"]
            if op == "eq":
                df = df[df[col].astype(str).str.strip() == str(params["filter_value"]).strip()]
            elif op == "neq":
                df = df[df[col].astype(str).str.strip() != str(params["filter_value"]).strip()]
            elif op == "gt":
                df = df[pd.to_numeric(df[col], errors="coerce") > float(params["filter_value"])]
            elif op == "lt":
                df = df[pd.to_numeric(df[col], errors="coerce") < float(params["filter_value"])]
            elif op == "gte":
                df = df[pd.to_numeric(df[col], errors="coerce") >= float(params["filter_value"])]
            elif op == "lte":
                df = df[pd.to_numeric(df[col], errors="coerce") <= float(params["filter_value"])]
            elif op == "contains":
                df = df[df[col].astype(str).str.lower().str.contains(str(params["filter_value"]).lower(), regex=False)]
        val_col = params["value_col"]
        series = pd.to_numeric(df[val_col], errors="coerce").dropna()
        metric = params["metric"]
        if metric == "count":
            return {"count": float(len(series))}
        if metric == "sum":
            return {"sum": round(float(series.sum()), 10)}
        if metric == "mean":
            return {"mean": round(float(series.mean()), 10)}
        if metric == "median":
            return {"median": round(float(series.median()), 10)}
        if metric == "min":
            return {"min": round(float(series.min()), 10)}
        if metric == "max":
            return {"max": round(float(series.max()), 10)}
        if metric == "std":
            return {"std": round(float(series.std(ddof=1)), 10)}
        raise ValueError(f"Unknown metric: {metric}")

    if operation == "csv_sort_first":
        df = pd.read_csv(fixture_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if "filter_field" in params:
            df = df[df[params["filter_field"]].astype(str).str.strip() == str(params["filter_value"]).strip()]
        by = params["by"]
        desc = bool(params.get("descending", False))
        numeric = bool(params.get("numeric", True))
        if numeric:
            df["_sort_key"] = pd.to_numeric(df[by], errors="raise")
            sorted_df = df.sort_values(by="_sort_key", ascending=not desc, kind="mergesort").drop(
                columns=["_sort_key"]
            )
        else:
            sorted_df = df.sort_values(by=by, ascending=not desc, kind="mergesort")
        first = sorted_df.iloc[0].to_dict()
        return {str(k): str(v) for k, v in first.items()}

    if operation == "csv_sort_top_k":
        df = pd.read_csv(fixture_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if "filter_field" in params:
            op = params.get("filter_op", "eq")
            col = params["filter_field"]
            if op == "eq":
                df = df[df[col].astype(str).str.strip() == str(params["filter_value"]).strip()]
            elif op == "neq":
                df = df[df[col].astype(str).str.strip() != str(params["filter_value"]).strip()]
        by = params["by"]
        desc = bool(params.get("descending", False))
        numeric = bool(params.get("numeric", True))
        k = int(params["k"])
        if numeric:
            df["_sort_key"] = pd.to_numeric(df[by], errors="raise")
            sorted_df = df.sort_values(by="_sort_key", ascending=not desc, kind="mergesort").drop(
                columns=["_sort_key"]
            )
        else:
            sorted_df = df.sort_values(by=by, ascending=not desc, kind="mergesort")
        if params.get("columns"):
            sorted_df = sorted_df[list(params["columns"])]
        return [{str(c): str(v) for c, v in row.items()} for row in sorted_df.head(k).to_dict(orient="records")]

    if operation == "csv_normalize_first":
        df = pd.read_csv(fixture_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if "filter_field" in params:
            op = params.get("filter_op", "eq")
            col = params["filter_field"]
            if op == "eq":
                df = df[df[col].astype(str).str.strip() == str(params["filter_value"]).strip()]
            elif op == "neq":
                df = df[df[col].astype(str).str.strip() != str(params["filter_value"]).strip()]
        field = params["field"]
        method = params.get("method", "minmax")
        vals = pd.to_numeric(df[field], errors="raise")
        norm_col = f"{field}_norm"
        if method == "minmax":
            lo, hi = float(vals.min()), float(vals.max())
            df[norm_col] = ((vals - lo) / (hi - lo)).round(10)
        else:
            mu, sd = float(vals.mean()), float(vals.std(ddof=1))
            df[norm_col] = ((vals - mu) / sd).round(10)
        row0 = df.iloc[0].to_dict()
        return {str(k): (float(v) if k == norm_col else str(v)) for k, v in row0.items()}

    if operation == "csv_group_sort_first":
        df = pd.read_csv(fixture_path, encoding="utf-8-sig")
        if "filter_field" in params:
            op = params.get("filter_op", "eq")
            col = params["filter_field"]
            if op == "eq":
                df = df[df[col].astype(str).str.strip() == str(params["filter_value"]).strip()]
            elif op == "neq":
                df = df[df[col].astype(str).str.strip() != str(params["filter_value"]).strip()]
        val_col = params["value_col"]
        group_col = params["group_col"]
        metric = params["metric"]
        desc = bool(params.get("descending", False))
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[group_col, val_col])
        grouped = df.groupby(group_col, dropna=True)[val_col]
        agg_s = getattr(grouped, metric)() if metric != "std" else grouped.std(ddof=1)
        rows = [{str(group_col): str(k), str(metric): round(float(v), 10)} for k, v in agg_s.items()]
        rows.sort(key=lambda r: (float(r[metric]), str(r[group_col])), reverse=desc)
        return rows[0]

    if operation == "json_path_group_mapping":
        raw = json.loads(fixture_path.read_text(encoding="utf-8-sig"))
        curr: Any = raw
        if params.get("key_path"):
            for part in str(params["key_path"]).split("."):
                curr = curr[part]
        df = pd.DataFrame(curr)
        if "filter_field" in params:
            df = df[df[params["filter_field"]].astype(str).str.strip() == str(params["filter_value"]).strip()]
        val_col = params["value_col"]
        df[val_col] = pd.to_numeric(df[val_col], errors="raise")
        grouped = getattr(df.groupby(params["group_col"])[val_col], params["metric"])()
        return {str(k): round(float(v), 10) for k, v in sorted(grouped.items(), key=lambda kv: str(kv[0]))}

    if operation == "json_path_aggregate":
        raw = json.loads(fixture_path.read_text(encoding="utf-8-sig"))
        curr: Any = raw
        if params.get("key_path"):
            for part in str(params["key_path"]).split("."):
                curr = curr[part]
        df = pd.DataFrame(curr)
        if "filter_field" in params:
            df = df[df[params["filter_field"]].astype(str).str.strip() == str(params["filter_value"]).strip()]
        series = pd.to_numeric(df[params["value_col"]], errors="raise")
        metric = params["metric"]
        val = float(len(series)) if metric == "count" else float(getattr(series, metric)())
        return {metric: round(val, 10)}

    if operation == "json_extract_scalar":
        raw = json.loads(fixture_path.read_text(encoding="utf-8-sig"))
        curr: Any = raw
        for part in str(params["path"]).split("."):
            curr = curr[part]
        return {"value": curr}

    if operation == "json_extract_mapping":
        raw = json.loads(fixture_path.read_text(encoding="utf-8-sig"))
        curr: Any = raw
        for part in str(params["path"]).split("."):
            curr = curr[part]
        return dict(curr)

    if operation == "txt_search_lines":
        text = fixture_path.read_text(encoding="utf-8-sig")
        q = str(params["query"])
        cs = bool(params.get("case_sensitive", False))
        lines = [ln for ln in text.splitlines() if ln.strip() != ""] if params.get("strip_empty") else text.splitlines()
        return [ln for ln in lines if (q in ln if cs else q.lower() in ln.lower())]

    if operation == "txt_count_matches":
        text = fixture_path.read_text(encoding="utf-8-sig")
        q = str(params["query"])
        cs = bool(params.get("case_sensitive", False))
        lines = text.splitlines()
        cnt = sum(1 for ln in lines if (q in ln if cs else q.lower() in ln.lower()))
        return {"count": cnt}

    if operation == "txt_extract_kv":
        text = fixture_path.read_text(encoding="utf-8-sig")
        delim = str(params.get("delimiter", ":"))
        out: dict[str, str] = {}
        for ln in text.splitlines():
            if delim in ln:
                k, v = ln.split(delim, 1)
                if k.strip():
                    out[k.strip()] = v.strip()
        return out

    if operation == "txt_stats":
        text = fixture_path.read_text(encoding="utf-8-sig")
        lines = text.splitlines()
        nonempty = [ln for ln in lines if ln.strip()]
        words = [w for ln in lines for w in ln.split()]
        return {
            "line_count": len(lines),
            "nonempty_line_count": len(nonempty),
            "word_count": len(words),
            "char_count": len(text),
        }

    raise ValueError(f"Unsupported oracle operation: {operation!r}")


def _values_equal(expected: Any, actual: Any, tol: float = 1e-6) -> bool:
    if type(expected) is bool or type(actual) is bool:
        return expected is actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if math.isnan(float(expected)) or math.isnan(float(actual)):
            return False
        return math.isclose(float(expected), float(actual), rel_tol=tol, abs_tol=tol)
    if isinstance(expected, dict) and isinstance(actual, dict):
        if list(expected.keys()) != list(actual.keys()) and set(expected.keys()) != set(actual.keys()):
            return False
        return all(k in actual and _values_equal(v, actual[k], tol=tol) for k, v in expected.items())
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_values_equal(e, a, tol=tol) for e, a in zip(expected, actual, strict=True))
    return expected == actual


def score_attempt(
    task: BenchmarkTask,
    terminal_status: TerminalStatus,
    actual_output: Any,
    actual_output_type: str | None = None,
) -> ScoringRecord:
    """Evaluate a completed attempt strictly after execution finishes."""
    exp_action = task.oracle.expected_action

    if exp_action == "reject":
        ok = terminal_status == TerminalStatus.REJECTED_APPROPRIATELY
        return ScoringRecord(
            scored=True,
            correct=None,
            appropriate_rejection=ok,
            appropriate_clarification=None,
            oracle_status="scored_rejection",
            notes="Expected rejection" if ok else f"Expected reject, got {terminal_status.value}",
        )

    if exp_action == "clarify":
        ok = terminal_status == TerminalStatus.CLARIFIED
        return ScoringRecord(
            scored=True,
            correct=None,
            appropriate_rejection=None,
            appropriate_clarification=ok,
            oracle_status="scored_clarification",
            notes="Expected clarification" if ok else f"Expected clarify, got {terminal_status.value}",
        )

    # Expected execute
    if terminal_status != TerminalStatus.COMPLETED:
        return ScoringRecord(
            scored=True,
            correct=False,
            oracle_status="scored_failed_execution",
            notes=f"Expected completed execution, got {terminal_status.value}",
        )

    if actual_output_type is not None and actual_output_type != task.oracle.expected_output_shape:
        return ScoringRecord(
            scored=True,
            correct=False,
            oracle_status="scored_shape_mismatch",
            notes=f"Shape mismatch: expected {task.oracle.expected_output_shape}, got {actual_output_type}",
        )

    matched = _values_equal(task.oracle.expected_output, actual_output)
    return ScoringRecord(
        scored=True,
        correct=matched,
        oracle_status="scored_exact" if matched else "scored_value_mismatch",
        notes="" if matched else "Output values do not match independent oracle",
    )


def classify_qualification_failure(
    task: BenchmarkTask,
    terminal_status: TerminalStatus,
    failure_category: FailureCategory,
    initial_failure_category: FailureCategory,
    initial_plan: ExecutionPlan | None,
    final_plan: ExecutionPlan | None,
    actual_output: Any,
    actual_output_type: str | None,
) -> ScoringRecord:
    """Extended post-hoc qualification scorer with fine-grained failure taxonomy."""
    base = score_attempt(task, terminal_status, actual_output, actual_output_type=actual_output_type)
    init_json_ok = initial_plan is not None
    final_json_ok = final_plan is not None
    init_plan_ok = init_json_ok and initial_failure_category == FailureCategory.NONE
    final_plan_ok = final_json_ok and terminal_status in {
        TerminalStatus.COMPLETED,
        TerminalStatus.REJECTED_APPROPRIATELY,
        TerminalStatus.CLARIFIED,
        TerminalStatus.FAILED_EXECUTION,
    }

    fc = "none"
    exp = task.oracle.expected_action
    if exp == "reject" and base.appropriate_rejection is False:
        fc = (
            "infrastructure_failure"
            if terminal_status in {TerminalStatus.FAILED_INFERENCE, TerminalStatus.INFRA_ERROR}
            else ("inference_timeout" if terminal_status == TerminalStatus.TIMEOUT else "missed_rejection")
        )
    elif exp == "clarify" and base.appropriate_clarification is False:
        fc = (
            "infrastructure_failure"
            if terminal_status in {TerminalStatus.FAILED_INFERENCE, TerminalStatus.INFRA_ERROR}
            else ("inference_timeout" if terminal_status == TerminalStatus.TIMEOUT else "missed_clarification")
        )
    elif exp == "execute" and base.correct is False:
        if failure_category == FailureCategory.CONTEXT_OVERFLOW:
            fc = "context_overflow"
        elif failure_category in {FailureCategory.MODEL_TIMEOUT, FailureCategory.EXECUTION_TIMEOUT}:
            fc = "inference_timeout"
        elif failure_category in {FailureCategory.MODEL_UNAVAILABLE, FailureCategory.UNSUPPORTED_OPTION, FailureCategory.LOW_DISK_ABORT}:
            fc = "infrastructure_failure"
        elif failure_category == FailureCategory.INVALID_JSON:
            fc = "invalid_json"
        elif failure_category == FailureCategory.SCHEMA_VALIDATION_ERROR:
            fc = "invalid_schema"
        elif failure_category == FailureCategory.UNKNOWN_TOOL:
            fc = "unsupported_tool"
        elif failure_category in {
            FailureCategory.INVALID_TOOL_ARGS,
            FailureCategory.TYPE_MISMATCH,
            FailureCategory.PLAN_LENGTH_EXCEEDED,
            FailureCategory.WORKSPACE_VIOLATION,
        }:
            fc = "invalid_arguments"
        elif failure_category in {
            FailureCategory.COLUMN_NOT_FOUND,
            FailureCategory.KEY_NOT_FOUND,
            FailureCategory.NON_NUMERIC_DATA,
            FailureCategory.EMPTY_INPUT,
            FailureCategory.INPUT_LIMIT_EXCEEDED,
            FailureCategory.OUTPUT_LIMIT_EXCEEDED,
        }:
            fc = "execution_failure"
        elif terminal_status == TerminalStatus.REJECTED_APPROPRIATELY:
            fc = "false_rejection"
        elif terminal_status == TerminalStatus.CLARIFIED:
            fc = "false_clarification"
        elif terminal_status == TerminalStatus.FAILED_EXECUTION:
            fc = "execution_failure"
        elif final_plan is not None:
            tools = [s.tool for s in final_plan.steps]
            op = task.oracle.operation
            if op == "csv_filter_group_mapping" and "records_to_mapping" not in tools and "group_aggregate" in tools:
                fc = "missing_required_steps"
            elif op == "csv_filter_group_mapping" and "filter_rows" not in tools and "filter_field" in task.oracle.params:
                fc = "missing_required_steps"
            elif base.oracle_status == "scored_shape_mismatch":
                fc = "incorrect_output_shape"
            elif op == "csv_sort_first" and "sort_rows" not in tools:
                fc = "incorrect_tool_selection"
            elif op == "csv_aggregate" and "aggregate" not in tools:
                fc = "incorrect_tool_selection"
            elif op == "txt_search_lines" and "search_text" not in tools:
                fc = "incorrect_tool_selection"
            elif op == "txt_count_matches" and "count_matches" not in tools:
                fc = "incorrect_tool_selection"
            else:
                fc = "incorrect_parameters"
        elif base.oracle_status == "scored_shape_mismatch":
            fc = "incorrect_output_shape"
        else:
            fc = "runtime_error"

    return base.model_copy(
        update={
            "initial_json_valid": init_json_ok,
            "final_json_valid": final_json_ok,
            "initial_plan_valid": init_plan_ok,
            "final_plan_valid": final_plan_ok,
            "failure_class": fc,
        }
    )
