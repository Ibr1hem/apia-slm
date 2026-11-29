"""Allowlisted deterministic tool registry for APIA-SLM."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apia.contracts import (
    DataEnvelope,
    DataEnvelopeType,
    FailureCategory,
    ToolDefinition,
    ToolParameterSpec,
)

DEFAULT_MAX_INPUT_BYTES = 10 * 1024 * 1024  # 10 MiB
DEFAULT_MAX_OUTPUT_BYTES = 5 * 1024 * 1024  # 5 MiB
NUMERIC_ROUND_DIGITS = 10


class ToolExecutionError(Exception):
    """Typed deterministic execution failure raised by tools or workspace guard."""

    def __init__(self, category: FailureCategory, message: str) -> None:
        super().__init__(message)
        self.category = category
        self.message = message


@dataclass(frozen=True)
class RegisteredTool:
    """Pairs a public typed ToolDefinition with its deterministic implementation."""

    definition: ToolDefinition
    handler: Callable[[DataEnvelope | None, dict[str, Any], Path, int], DataEnvelope]


def _resolve_workspace_file(workspace_dir: Path, filename: str, max_input_bytes: int) -> Path:
    """Resolve a filename strictly inside workspace_dir without path traversal."""
    if not filename or Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ToolExecutionError(
            FailureCategory.WORKSPACE_VIOLATION,
            f"Disallowed file reference outside workspace: {filename!r}",
        )
    resolved_root = workspace_dir.resolve()
    candidate = (resolved_root / filename).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise ToolExecutionError(
            FailureCategory.WORKSPACE_VIOLATION,
            f"Path escapes workspace boundary: {filename!r}",
        ) from exc
    if not candidate.exists() or not candidate.is_file():
        raise ToolExecutionError(
            FailureCategory.INVALID_REQUEST,
            f"Input file not found in workspace: {filename!r}",
        )
    size = candidate.stat().st_size
    if size == 0:
        raise ToolExecutionError(FailureCategory.EMPTY_INPUT, f"Input file is empty: {filename!r}")
    if size > max_input_bytes:
        raise ToolExecutionError(
            FailureCategory.INPUT_LIMIT_EXCEEDED,
            f"Input file exceeds {max_input_bytes} bytes: {size}",
        )
    return candidate


def _is_missing(val: Any) -> bool:
    return val is None or (isinstance(val, str) and val.strip() == "")


def _to_float(val: Any, context: str) -> float:
    if isinstance(val, bool):
        raise ToolExecutionError(FailureCategory.NON_NUMERIC_DATA, f"Boolean not numeric in {context}")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ToolExecutionError(
            FailureCategory.NON_NUMERIC_DATA, f"Non-numeric value {val!r} in {context}"
        ) from exc
    if not math.isfinite(num):
        raise ToolExecutionError(FailureCategory.NON_NUMERIC_DATA, f"Non-finite number in {context}")
    return num


def _round_num(val: float) -> float:
    rounded = round(val, NUMERIC_ROUND_DIGITS)
    return 0.0 if rounded == 0.0 else rounded


def _require_rows(env: DataEnvelope | None) -> list[dict[str, Any]]:
    if env is None or env.envelope_type != DataEnvelopeType.ROWS or not isinstance(env.payload, list):
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Expected ROWS input envelope")
    return env.payload


def _require_column(rows: list[dict[str, Any]], col: str) -> None:
    if not rows:
        raise ToolExecutionError(FailureCategory.EMPTY_INPUT, f"No rows available to access column {col!r}")
    if col not in rows[0]:
        raise ToolExecutionError(FailureCategory.COLUMN_NOT_FOUND, f"Column {col!r} not found")


def _compute_metric(values: list[float], metric: str) -> float:
    if not values:
        raise ToolExecutionError(FailureCategory.EMPTY_INPUT, f"No values for metric {metric!r}")
    if metric == "count":
        return float(len(values))
    if metric == "sum":
        return _round_num(math.fsum(values))
    if metric == "mean":
        return _round_num(math.fsum(values) / len(values))
    if metric == "median":
        return _round_num(float(statistics.median(values)))
    if metric == "min":
        return _round_num(min(values))
    if metric == "max":
        return _round_num(max(values))
    if metric == "std":
        if len(values) < 2:
            raise ToolExecutionError(
                FailureCategory.EMPTY_INPUT, "Sample std requires at least 2 numeric values"
            )
        return _round_num(float(statistics.stdev(values)))
    raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, f"Unsupported metric: {metric!r}")


def _extract_numeric_series(
    rows: list[dict[str, Any]], field: str, null_policy: str
) -> list[float]:
    _require_column(rows, field)
    nums: list[float] = []
    for idx, row in enumerate(rows):
        raw = row.get(field)
        if _is_missing(raw):
            if null_policy == "fail":
                raise ToolExecutionError(
                    FailureCategory.NON_NUMERIC_DATA, f"Missing value at row {idx} for {field!r}"
                )
            continue
        nums.append(_to_float(raw, f"column '{field}' row {idx}"))
    return nums


# --- Tool Handlers ---


def _read_csv(_env: DataEnvelope | None, args: dict[str, Any], ws: Path, max_b: int) -> DataEnvelope:
    path = _resolve_workspace_file(ws, str(args["file"]), max_b)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ToolExecutionError(FailureCategory.EMPTY_INPUT, "CSV file has no header row")
            rows = [dict(r) for r in reader]
    except UnicodeDecodeError as exc:
        raise ToolExecutionError(FailureCategory.INVALID_REQUEST, f"Invalid UTF-8 CSV: {exc}") from exc
    if not rows:
        raise ToolExecutionError(FailureCategory.EMPTY_INPUT, "CSV file contains header only (0 rows)")
    return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=rows, row_count=len(rows))


def _filter_rows(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    field = str(args["field"])
    op = str(args["op"])
    target = args["value"]
    null_policy = str(args.get("null_policy", "drop"))
    _require_column(rows, field)

    allowed_ops = {"eq", "neq", "gt", "lt", "gte", "lte", "contains"}
    if op not in allowed_ops:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, f"Invalid filter op: {op!r}")

    numeric_target = _to_float(target, "filter target") if op in {"gt", "lt", "gte", "lte"} else None
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        val = row.get(field)
        if _is_missing(val):
            if null_policy == "fail":
                raise ToolExecutionError(FailureCategory.NON_NUMERIC_DATA, f"Null in {field!r} row {idx}")
            continue
        if op == "eq":
            if str(val).strip() == str(target).strip():
                out.append(row)
        elif op == "neq":
            if str(val).strip() != str(target).strip():
                out.append(row)
        elif op == "contains":
            if str(target).lower() in str(val).lower():
                out.append(row)
        else:
            num_val = _to_float(val, f"filter column '{field}' row {idx}")
            assert numeric_target is not None
            if (
                (op == "gt" and num_val > numeric_target)
                or (op == "lt" and num_val < numeric_target)
                or (op == "gte" and num_val >= numeric_target)
                or (op == "lte" and num_val <= numeric_target)
            ):
                out.append(row)
    return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=out, row_count=len(out))


def _select_columns(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    cols = args["columns"]
    if not isinstance(cols, list) or not cols:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, "columns must be a non-empty list")
    for c in cols:
        _require_column(rows, str(c))
    out = [{str(c): row[str(c)] for c in cols} for row in rows]
    return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=out, row_count=len(out))


def _sort_rows(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    by = str(args["by"])
    descending = bool(args.get("descending", False))
    numeric = bool(args.get("numeric", True))
    null_pos = str(args.get("null_position", "last"))
    if null_pos not in {"first", "last"}:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, "null_position must be 'first' or 'last'")
    _require_column(rows, by)

    non_null: list[tuple[Any, int, dict[str, Any]]] = []
    null_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        val = row.get(by)
        if _is_missing(val):
            null_rows.append(row)
        elif numeric:
            non_null.append((_to_float(val, f"sort column '{by}' row {idx}"), idx, row))
        else:
            non_null.append((str(val), idx, row))

    # Stable tie-break: negate index on descending so original order is preserved deterministically
    non_null.sort(key=lambda item: (item[0], -item[1] if descending else item[1]), reverse=descending)
    ordered = [item[2] for item in non_null]
    combined = (null_rows + ordered) if null_pos == "first" else (ordered + null_rows)
    return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=combined, row_count=len(combined))


def _top_k(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    k = args["k"]
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, "k must be a positive integer")
    sliced = rows[:k]
    return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=sliced, row_count=len(sliced))


def _first_record(env: DataEnvelope | None, _args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    if not rows:
        raise ToolExecutionError(FailureCategory.EMPTY_INPUT, "Cannot take first_record of empty rows")
    return DataEnvelope(envelope_type=DataEnvelopeType.RECORD, payload=dict(rows[0]), row_count=1)


def _aggregate(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    value_col = str(args["value"])
    metric = str(args["metric"])
    null_policy = str(args.get("null_policy", "drop"))
    if metric == "count":
        _require_column(rows, value_col)
        if null_policy == "fail":
            for idx, r in enumerate(rows):
                if _is_missing(r.get(value_col)):
                    raise ToolExecutionError(
                        FailureCategory.NON_NUMERIC_DATA, f"Missing value at row {idx}"
                    )
        cnt = sum(1 for r in rows if not _is_missing(r.get(value_col)))
        return DataEnvelope(envelope_type=DataEnvelopeType.MAPPING, payload={"count": float(cnt)})
    nums = _extract_numeric_series(rows, value_col, null_policy)
    result = _compute_metric(nums, metric)
    return DataEnvelope(envelope_type=DataEnvelopeType.MAPPING, payload={metric: result})


def _group_aggregate(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    group_by = str(args["group_by"])
    value_col = str(args["value"])
    metric = str(args["metric"])
    null_policy = str(args.get("null_policy", "drop"))
    _require_column(rows, group_by)
    _require_column(rows, value_col)

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        g_val = row.get(group_by)
        if _is_missing(g_val):
            if null_policy == "fail":
                raise ToolExecutionError(FailureCategory.NON_NUMERIC_DATA, f"Missing group key in {group_by!r}")
            continue
        groups.setdefault(str(g_val), []).append(row)

    if not groups:
        raise ToolExecutionError(FailureCategory.EMPTY_INPUT, "No non-empty groups found")

    out: list[dict[str, Any]] = []
    for g_key in sorted(groups.keys()):
        g_rows = groups[g_key]
        if metric == "count":
            val = float(sum(1 for r in g_rows if not _is_missing(r.get(value_col))))
        else:
            nums = _extract_numeric_series(g_rows, value_col, null_policy)
            val = _compute_metric(nums, metric)
        out.append({group_by: g_key, metric: val})
    return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=out, row_count=len(out))


def _records_to_mapping(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    key_col = str(args["key"])
    val_col = str(args["value"])
    _require_column(rows, key_col)
    _require_column(rows, val_col)
    mapping: dict[str, Any] = {}
    for row in rows:
        k = str(row[key_col])
        if k in mapping:
            raise ToolExecutionError(FailureCategory.INVALID_REQUEST, f"Duplicate mapping key: {k!r}")
        mapping[k] = row[val_col]
    ordered = {k: mapping[k] for k in sorted(mapping.keys())}
    return DataEnvelope(envelope_type=DataEnvelopeType.MAPPING, payload=ordered)


def _normalize_column(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    rows = _require_rows(env)
    field = str(args["field"])
    method = str(args.get("method", "minmax"))
    if method not in {"minmax", "zscore"}:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, f"Invalid normalize method: {method!r}")
    nums = _extract_numeric_series(rows, field, null_policy="fail")
    if method == "minmax":
        lo, hi = min(nums), max(nums)
        span = hi - lo
        if span == 0.0:
            raise ToolExecutionError(FailureCategory.NON_NUMERIC_DATA, "Zero range for minmax normalization")
        out = [{**r, f"{field}_norm": _round_num((_to_float(r[field], field) - lo) / span)} for r in rows]
    else:
        if len(nums) < 2:
            raise ToolExecutionError(FailureCategory.EMPTY_INPUT, "zscore requires >= 2 rows")
        mu = math.fsum(nums) / len(nums)
        sd = statistics.stdev(nums)
        if sd == 0.0:
            raise ToolExecutionError(FailureCategory.NON_NUMERIC_DATA, "Zero stdev for zscore normalization")
        out = [{**r, f"{field}_norm": _round_num((_to_float(r[field], field) - mu) / sd)} for r in rows]
    return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=out, row_count=len(out))


def _read_json(_env: DataEnvelope | None, args: dict[str, Any], ws: Path, max_b: int) -> DataEnvelope:
    path = _resolve_workspace_file(ws, str(args["file"]), max_b)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ToolExecutionError(FailureCategory.INVALID_REQUEST, f"Invalid JSON file: {exc}") from exc
    if isinstance(data, list) and all(isinstance(x, dict) for x in data):
        return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=data, row_count=len(data))
    return DataEnvelope(envelope_type=DataEnvelopeType.JSON_OBJ, payload=data)


def _extract_json_path(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    if env is None or env.envelope_type not in {DataEnvelopeType.JSON_OBJ, DataEnvelopeType.MAPPING}:
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Expected JSON_OBJ or MAPPING input")
    path_str = str(args["path"]).strip()
    if not path_str:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, "path must be non-empty")
    curr: Any = env.payload
    for part in path_str.split("."):
        if isinstance(curr, dict) and part in curr:
            curr = curr[part]
        elif isinstance(curr, list) and part.isdigit() and 0 <= int(part) < len(curr):
            curr = curr[int(part)]
        else:
            raise ToolExecutionError(FailureCategory.KEY_NOT_FOUND, f"Path segment {part!r} not found")
    if isinstance(curr, list) and curr and all(isinstance(x, dict) for x in curr):
        return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=curr, row_count=len(curr))
    if isinstance(curr, list) and all(isinstance(x, str) for x in curr):
        return DataEnvelope(envelope_type=DataEnvelopeType.LIST_STR, payload=curr, row_count=len(curr))
    if isinstance(curr, dict):
        return DataEnvelope(envelope_type=DataEnvelopeType.MAPPING, payload=curr)
    if isinstance(curr, (int, float, str, bool)) or curr is None:
        return DataEnvelope(envelope_type=DataEnvelopeType.SCALAR, payload={"value": curr})
    return DataEnvelope(envelope_type=DataEnvelopeType.JSON_OBJ, payload=curr)


def _json_to_rows(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    key_path = args.get("key_path")
    target = env
    if key_path:
        target = _extract_json_path(env, {"path": str(key_path)}, _ws, _max_b)
    if target is None:
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Missing JSON input")
    payload = target.payload
    if not isinstance(payload, list) or not payload or not all(isinstance(x, dict) for x in payload):
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Target JSON value is not a non-empty object list")
    return DataEnvelope(envelope_type=DataEnvelopeType.ROWS, payload=payload, row_count=len(payload))


def _read_text(_env: DataEnvelope | None, args: dict[str, Any], ws: Path, max_b: int) -> DataEnvelope:
    path = _resolve_workspace_file(ws, str(args["file"]), max_b)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ToolExecutionError(FailureCategory.INVALID_REQUEST, f"Invalid UTF-8 text: {exc}") from exc
    return DataEnvelope(envelope_type=DataEnvelopeType.TEXT, payload=text)


def _split_lines(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    if env is None or env.envelope_type != DataEnvelopeType.TEXT or not isinstance(env.payload, str):
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Expected TEXT input")
    strip_empty = bool(args.get("strip_empty", True))
    lines = env.payload.splitlines()
    if strip_empty:
        lines = [ln for ln in lines if ln.strip() != ""]
    return DataEnvelope(envelope_type=DataEnvelopeType.LIST_STR, payload=lines, row_count=len(lines))


def _search_text(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    if env is None or env.envelope_type not in {DataEnvelopeType.TEXT, DataEnvelopeType.LIST_STR}:
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Expected TEXT or LIST_STR input")
    query = str(args["query"])
    if not query:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, "query must be non-empty")
    case_sensitive = bool(args.get("case_sensitive", False))
    lines = env.payload.splitlines() if isinstance(env.payload, str) else list(env.payload)
    if case_sensitive:
        matches = [ln for ln in lines if query in ln]
    else:
        q_low = query.lower()
        matches = [ln for ln in lines if q_low in ln.lower()]
    return DataEnvelope(envelope_type=DataEnvelopeType.LIST_STR, payload=matches, row_count=len(matches))


def _count_matches(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    if env is None or env.envelope_type not in {DataEnvelopeType.TEXT, DataEnvelopeType.LIST_STR}:
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Expected TEXT or LIST_STR input")
    query = str(args["query"])
    if not query:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, "query must be non-empty")
    case_sensitive = bool(args.get("case_sensitive", False))
    lines = env.payload.splitlines() if isinstance(env.payload, str) else list(env.payload)
    if case_sensitive:
        cnt = sum(1 for ln in lines if query in ln)
    else:
        q_low = query.lower()
        cnt = sum(1 for ln in lines if q_low in ln.lower())
    return DataEnvelope(envelope_type=DataEnvelopeType.MAPPING, payload={"count": cnt})


def _extract_key_values(env: DataEnvelope | None, args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    if env is None or env.envelope_type not in {DataEnvelopeType.TEXT, DataEnvelopeType.LIST_STR}:
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Expected TEXT or LIST_STR input")
    delim = str(args.get("delimiter", ":"))
    if not delim:
        raise ToolExecutionError(FailureCategory.INVALID_TOOL_ARGS, "delimiter must be non-empty")
    lines = env.payload.splitlines() if isinstance(env.payload, str) else list(env.payload)
    out: dict[str, str] = {}
    for ln in lines:
        if delim in ln:
            k, v = ln.split(delim, 1)
            key = k.strip()
            if key:
                out[key] = v.strip()
    return DataEnvelope(envelope_type=DataEnvelopeType.MAPPING, payload=out)


def _text_stats(env: DataEnvelope | None, _args: dict[str, Any], _ws: Path, _max_b: int) -> DataEnvelope:
    if env is None or env.envelope_type != DataEnvelopeType.TEXT or not isinstance(env.payload, str):
        raise ToolExecutionError(FailureCategory.TYPE_MISMATCH, "Expected TEXT input")
    lines = env.payload.splitlines()
    nonempty = [ln for ln in lines if ln.strip()]
    words = re.findall(r"\S+", env.payload)
    return DataEnvelope(
        envelope_type=DataEnvelopeType.MAPPING,
        payload={
            "line_count": len(lines),
            "nonempty_line_count": len(nonempty),
            "word_count": len(words),
            "char_count": len(env.payload),
        },
    )


# --- Registry Construction ---


def build_default_registry() -> dict[str, RegisteredTool]:
    """Build the allowlisted deterministic tool registry."""
    metrics = ["sum", "mean", "median", "std", "min", "max", "count"]
    tools = [
        RegisteredTool(
            ToolDefinition(
                name="read_csv",
                description="Read a workspace CSV file into tabular ROWS.",
                input_types=[],
                output_type=DataEnvelopeType.ROWS,
                is_source_reader=True,
                parameters=[ToolParameterSpec(name="file", param_type="string", description="Workspace CSV filename")],
            ),
            _read_csv,
        ),
        RegisteredTool(
            ToolDefinition(
                name="filter_rows",
                description="Filter tabular ROWS by a field comparison.",
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.ROWS,
                parameters=[
                    ToolParameterSpec(name="field", param_type="string", description="Column name"),
                    ToolParameterSpec(
                        name="op",
                        param_type="enum",
                        allowed_values=["eq", "neq", "gt", "lt", "gte", "lte", "contains"],
                        description="Comparison operator",
                    ),
                    ToolParameterSpec(name="value", param_type="string", description="Comparison value"),
                    ToolParameterSpec(
                        name="null_policy",
                        param_type="enum",
                        required=False,
                        allowed_values=["drop", "fail"],
                        default="drop",
                        description="Missing value policy",
                    ),
                ],
            ),
            _filter_rows,
        ),
        RegisteredTool(
            ToolDefinition(
                name="select_columns",
                description="Project specific columns from ROWS.",
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.ROWS,
                parameters=[
                    ToolParameterSpec(name="columns", param_type="string_list", description="Columns to keep")
                ],
            ),
            _select_columns,
        ),
        RegisteredTool(
            ToolDefinition(
                name="sort_rows",
                description="Sort ROWS by column with explicit numeric vs lexical mode.",
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.ROWS,
                parameters=[
                    ToolParameterSpec(name="by", param_type="string", description="Sort column"),
                    ToolParameterSpec(
                        name="descending", param_type="boolean", required=False, default=False, description="Sort descending"
                    ),
                    ToolParameterSpec(
                        name="numeric", param_type="boolean", required=False, default=True, description="Numeric sort vs lexical"
                    ),
                    ToolParameterSpec(
                        name="null_position",
                        param_type="enum",
                        required=False,
                        allowed_values=["first", "last"],
                        default="last",
                        description="Where missing values sort",
                    ),
                ],
            ),
            _sort_rows,
        ),
        RegisteredTool(
            ToolDefinition(
                name="top_k",
                description="Take the first k ROWS.",
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.ROWS,
                parameters=[ToolParameterSpec(name="k", param_type="integer", description="Positive row limit")],
            ),
            _top_k,
        ),
        RegisteredTool(
            ToolDefinition(
                name="first_record",
                description="Return the first row as a RECORD.",
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.RECORD,
                parameters=[],
            ),
            _first_record,
        ),
        RegisteredTool(
            ToolDefinition(
                name="aggregate",
                description="Aggregate a numeric column across all ROWS into a final {metric: value} MAPPING.",
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.MAPPING,
                parameters=[
                    ToolParameterSpec(name="value", param_type="string", description="Target column"),
                    ToolParameterSpec(name="metric", param_type="enum", allowed_values=metrics, description="Metric"),
                    ToolParameterSpec(
                        name="null_policy",
                        param_type="enum",
                        required=False,
                        allowed_values=["drop", "fail"],
                        default="drop",
                        description="Missing value policy",
                    ),
                ],
            ),
            _aggregate,
        ),
        RegisteredTool(
            ToolDefinition(
                name="group_aggregate",
                description=(
                    "Group ROWS by group_by and compute metric on value; "
                    "outputs ROWS with columns [group_by, <metric>] (e.g. column 'mean' or 'sum')."
                ),
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.ROWS,
                parameters=[
                    ToolParameterSpec(name="group_by", param_type="string", description="Grouping column"),
                    ToolParameterSpec(name="value", param_type="string", description="Target column"),
                    ToolParameterSpec(name="metric", param_type="enum", allowed_values=metrics, description="Metric"),
                    ToolParameterSpec(
                        name="null_policy",
                        param_type="enum",
                        required=False,
                        allowed_values=["drop", "fail"],
                        default="drop",
                        description="Missing value policy",
                    ),
                ],
            ),
            _group_aggregate,
        ),
        RegisteredTool(
            ToolDefinition(
                name="records_to_mapping",
                description=(
                    "Convert ROWS into a sorted {key: value} MAPPING "
                    "(after group_aggregate, set value to the metric name, e.g. 'mean' or 'sum')."
                ),
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.MAPPING,
                parameters=[
                    ToolParameterSpec(name="key", param_type="string", description="Key column"),
                    ToolParameterSpec(name="value", param_type="string", description="Value column"),
                ],
            ),
            _records_to_mapping,
        ),
        RegisteredTool(
            ToolDefinition(
                name="normalize_column",
                description="Add a normalized column (<field>_norm) using minmax or zscore.",
                input_types=[DataEnvelopeType.ROWS],
                output_type=DataEnvelopeType.ROWS,
                parameters=[
                    ToolParameterSpec(name="field", param_type="string", description="Numeric column"),
                    ToolParameterSpec(
                        name="method",
                        param_type="enum",
                        required=False,
                        allowed_values=["minmax", "zscore"],
                        default="minmax",
                        description="Normalization method",
                    ),
                ],
            ),
            _normalize_column,
        ),
        RegisteredTool(
            ToolDefinition(
                name="read_json",
                description="Read a workspace JSON file into JSON_OBJ or ROWS.",
                input_types=[],
                output_type=DataEnvelopeType.JSON_OBJ,
                is_source_reader=True,
                parameters=[ToolParameterSpec(name="file", param_type="string", description="Workspace JSON filename")],
            ),
            _read_json,
        ),
        RegisteredTool(
            ToolDefinition(
                name="extract_json_path",
                description="Extract a dot-separated path from a JSON_OBJ or MAPPING.",
                input_types=[DataEnvelopeType.JSON_OBJ, DataEnvelopeType.MAPPING],
                output_type=DataEnvelopeType.JSON_OBJ,
                parameters=[ToolParameterSpec(name="path", param_type="string", description="Dot-separated path")],
            ),
            _extract_json_path,
        ),
        RegisteredTool(
            ToolDefinition(
                name="json_to_rows",
                description="Convert a JSON object array (optionally at key_path) to ROWS.",
                input_types=[DataEnvelopeType.JSON_OBJ, DataEnvelopeType.MAPPING],
                output_type=DataEnvelopeType.ROWS,
                parameters=[
                    ToolParameterSpec(
                        name="key_path", param_type="string", required=False, description="Optional dot path to array"
                    )
                ],
            ),
            _json_to_rows,
        ),
        RegisteredTool(
            ToolDefinition(
                name="read_text",
                description="Read a workspace TXT/MD file into TEXT.",
                input_types=[],
                output_type=DataEnvelopeType.TEXT,
                is_source_reader=True,
                parameters=[ToolParameterSpec(name="file", param_type="string", description="Workspace text filename")],
            ),
            _read_text,
        ),
        RegisteredTool(
            ToolDefinition(
                name="split_lines",
                description="Split TEXT into LIST_STR lines.",
                input_types=[DataEnvelopeType.TEXT],
                output_type=DataEnvelopeType.LIST_STR,
                parameters=[
                    ToolParameterSpec(
                        name="strip_empty", param_type="boolean", required=False, default=True, description="Drop blank lines"
                    )
                ],
            ),
            _split_lines,
        ),
        RegisteredTool(
            ToolDefinition(
                name="search_text",
                description="Filter matching lines from TEXT or LIST_STR.",
                input_types=[DataEnvelopeType.TEXT, DataEnvelopeType.LIST_STR],
                output_type=DataEnvelopeType.LIST_STR,
                parameters=[
                    ToolParameterSpec(name="query", param_type="string", description="Search substring"),
                    ToolParameterSpec(
                        name="case_sensitive", param_type="boolean", required=False, default=False, description="Case sensitivity"
                    ),
                ],
            ),
            _search_text,
        ),
        RegisteredTool(
            ToolDefinition(
                name="count_matches",
                description="Count lines matching query in TEXT or LIST_STR.",
                input_types=[DataEnvelopeType.TEXT, DataEnvelopeType.LIST_STR],
                output_type=DataEnvelopeType.MAPPING,
                parameters=[
                    ToolParameterSpec(name="query", param_type="string", description="Search substring"),
                    ToolParameterSpec(
                        name="case_sensitive", param_type="boolean", required=False, default=False, description="Case sensitivity"
                    ),
                ],
            ),
            _count_matches,
        ),
        RegisteredTool(
            ToolDefinition(
                name="extract_key_values",
                description="Extract delimiter-separated key-value pairs from TEXT or LIST_STR into MAPPING.",
                input_types=[DataEnvelopeType.TEXT, DataEnvelopeType.LIST_STR],
                output_type=DataEnvelopeType.MAPPING,
                parameters=[
                    ToolParameterSpec(
                        name="delimiter", param_type="string", required=False, default=":", description="Separator"
                    )
                ],
            ),
            _extract_key_values,
        ),
        RegisteredTool(
            ToolDefinition(
                name="text_stats",
                description="Compute line, nonempty line, word, and character counts for TEXT.",
                input_types=[DataEnvelopeType.TEXT],
                output_type=DataEnvelopeType.MAPPING,
                parameters=[],
            ),
            _text_stats,
        ),
    ]
    return {t.definition.name: t for t in tools}
