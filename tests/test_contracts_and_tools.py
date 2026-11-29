"""Tests for contracts, deterministic tool registry, numerical edge cases, and Hypothesis properties."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from apia.contracts import (
    DataEnvelopeType,
    ExecutionPlan,
    FailureCategory,
    PlanStep,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.runtime import inspect_artifact


def _make_request(ws: Path, filename: str, instruction: str = "test") -> TaskRequest:
    art = inspect_artifact(ws, filename, artifact_id="t1")
    return TaskRequest(task_id="t1", instruction=instruction, artifact=art)


def test_strict_contract_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PlanStep.model_validate({"tool": "read_csv", "args": {"file": "a.csv"}, "unexpected": 1})


def test_csv_numeric_vs_lexical_sort_and_null_handling(tmp_path: Path) -> None:
    csv_path = tmp_path / "nums.csv"
    csv_path.write_text(
        "id,val\n"
        "a,10\n"
        "b,2\n"
        "c,\n"
        "d,3.5\n",
        encoding="utf-8",
    )
    req = _make_request(tmp_path, "nums.csv")
    ex = DeterministicExecutor()

    # Numeric ascending: 2, 3.5, 10, null last -> first is b (2)
    plan_num = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "nums.csv"}),
            PlanStep(tool="sort_rows", args={"by": "val", "descending": False, "numeric": True}),
            PlanStep(tool="first_record", args={}),
        ]
    )
    out_num = ex.execute(plan_num, req, tmp_path)
    assert out_num.status == TerminalStatus.COMPLETED
    assert out_num.output_payload["id"] == "b"

    # Lexical ascending: "10" < "2" < "3.5" -> first is a (10)
    plan_lex = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "nums.csv"}),
            PlanStep(tool="sort_rows", args={"by": "val", "descending": False, "numeric": False}),
            PlanStep(tool="first_record", args={}),
        ]
    )
    out_lex = ex.execute(plan_lex, req, tmp_path)
    assert out_lex.status == TerminalStatus.COMPLETED
    assert out_lex.output_payload["id"] == "a"

    # null_policy="fail" on aggregate rejects missing cell
    plan_fail_null = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "nums.csv"}),
            PlanStep(tool="aggregate", args={"value": "val", "metric": "sum", "null_policy": "fail"}),
        ]
    )
    out_fail = ex.execute(plan_fail_null, req, tmp_path)
    assert out_fail.status == TerminalStatus.FAILED_EXECUTION
    assert out_fail.failure_category == FailureCategory.NON_NUMERIC_DATA

    # null_policy="drop" computes exact float sum 15.5
    plan_drop_null = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "nums.csv"}),
            PlanStep(tool="aggregate", args={"value": "val", "metric": "sum", "null_policy": "drop"}),
        ]
    )
    out_ok = ex.execute(plan_drop_null, req, tmp_path)
    assert out_ok.status == TerminalStatus.COMPLETED
    assert out_ok.output_payload == {"sum": 15.5}


def test_csv_group_mapping_and_normalize_edge_cases(tmp_path: Path) -> None:
    (tmp_path / "g.csv").write_text(
        "team,score\nA,0.1\nA,0.2\nB,0.3\n",
        encoding="utf-8",
    )
    req = _make_request(tmp_path, "g.csv")
    ex = DeterministicExecutor()
    plan = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "g.csv"}),
            PlanStep(tool="group_aggregate", args={"group_by": "team", "value": "score", "metric": "sum"}),
            PlanStep(tool="records_to_mapping", args={"key": "team", "value": "sum"}),
        ]
    )
    out = ex.execute(plan, req, tmp_path)
    assert out.status == TerminalStatus.COMPLETED
    assert out.output_type == DataEnvelopeType.MAPPING
    # Checks IEEE-754 0.1 + 0.2 rounding fix
    assert out.output_payload == {"A": 0.3, "B": 0.3}

    # Zero-range normalization fails cleanly
    (tmp_path / "const.csv").write_text("x\n5\n5\n", encoding="utf-8")
    req_c = _make_request(tmp_path, "const.csv")
    out_c = ex.execute(
        ExecutionPlan(
            steps=[
                PlanStep(tool="read_csv", args={"file": "const.csv"}),
                PlanStep(tool="normalize_column", args={"field": "x", "method": "minmax"}),
            ]
        ),
        req_c,
        tmp_path,
    )
    assert out_c.status == TerminalStatus.FAILED_EXECUTION
    assert out_c.failure_category == FailureCategory.NON_NUMERIC_DATA


def test_json_and_text_tools(tmp_path: Path) -> None:
    (tmp_path / "d.json").write_text(
        json.dumps({"meta": {"ver": 2}, "items": [{"k": "x", "v": 4}, {"k": "x", "v": 6}]}),
        encoding="utf-8",
    )
    ex = DeterministicExecutor()
    req_j = _make_request(tmp_path, "d.json")
    out_j = ex.execute(
        ExecutionPlan(
            steps=[
                PlanStep(tool="read_json", args={"file": "d.json"}),
                PlanStep(tool="json_to_rows", args={"key_path": "items"}),
                PlanStep(tool="aggregate", args={"value": "v", "metric": "mean"}),
            ]
        ),
        req_j,
        tmp_path,
    )
    assert out_j.status == TerminalStatus.COMPLETED
    assert out_j.output_payload == {"mean": 5.0}

    (tmp_path / "notes.txt").write_text("host: localhost\nport: 11434\n\nWARN low disk\n", encoding="utf-8")
    req_t = _make_request(tmp_path, "notes.txt")
    out_kv = ex.execute(
        ExecutionPlan(
            steps=[
                PlanStep(tool="read_text", args={"file": "notes.txt"}),
                PlanStep(tool="extract_key_values", args={"delimiter": ":"}),
            ]
        ),
        req_t,
        tmp_path,
    )
    assert out_kv.status == TerminalStatus.COMPLETED
    assert out_kv.output_payload == {"host": "localhost", "port": "11434"}


@given(vals=st.lists(st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False), min_size=2, max_size=20))
@settings(max_examples=25, deadline=None)
def test_property_row_permutation_invariance_and_sort_order(tmp_path_factory: pytest.TempPathFactory, vals: list[float]) -> None:
    ws = tmp_path_factory.mktemp("hyp")
    with (ws / "a.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "v"])
        for i, v in enumerate(vals):
            w.writerow([i, v])
    with (ws / "b.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "v"])
        for i, v in reversed(list(enumerate(vals))):
            w.writerow([i, v])

    ex = DeterministicExecutor()
    req_a = _make_request(ws, "a.csv")
    req_b = _make_request(ws, "b.csv")
    out_a = ex.execute(
        ExecutionPlan(
            steps=[
                PlanStep(tool="read_csv", args={"file": "a.csv"}),
                PlanStep(tool="aggregate", args={"value": "v", "metric": "sum"}),
            ]
        ),
        req_a,
        ws,
    )
    out_b = ex.execute(
        ExecutionPlan(
            steps=[
                PlanStep(tool="read_csv", args={"file": "b.csv"}),
                PlanStep(tool="aggregate", args={"value": "v", "metric": "sum"}),
            ]
        ),
        req_b,
        ws,
    )
    assert out_a.status == TerminalStatus.COMPLETED
    assert out_b.status == TerminalStatus.COMPLETED
    assert abs(out_a.output_payload["sum"] - out_b.output_payload["sum"]) < 1e-6

    out_sort = ex.execute(
        ExecutionPlan(
            steps=[
                PlanStep(tool="read_csv", args={"file": "b.csv"}),
                PlanStep(tool="sort_rows", args={"by": "v", "descending": False, "numeric": True}),
                PlanStep(tool="first_record", args={}),
            ]
        ),
        req_b,
        ws,
    )
    assert out_sort.status == TerminalStatus.COMPLETED
    assert abs(float(out_sort.output_payload["v"]) - min(vals)) < 1e-9
