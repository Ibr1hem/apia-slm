"""Tests for independent reference oracle, discriminative fixtures, and anti-leakage."""

from __future__ import annotations

from pathlib import Path

from apia.contracts import TerminalStatus
from benchmark import (
    BenchmarkTask,
    OracleSpec,
    create_dev_pilot_benchmark,
    score_attempt,
    validate_benchmark_integrity,
)


def test_dev_pilot_benchmark_passes_integrity_and_isolation(tmp_path: Path) -> None:
    manifest, tasks = create_dev_pilot_benchmark(tmp_path / "bm")
    assert manifest.exists()
    assert len(tasks) == 9

    report = validate_benchmark_integrity(tasks, tmp_path / "bm" / "fixtures")
    assert report.passed, f"Integrity errors: {report.errors}"

    # Verify public TaskRequest strips all oracle/expected outputs
    req = tasks[0].to_public_task_request(tmp_path / "bm" / "fixtures")
    dumped = req.model_dump_json()
    assert "expected_output" not in dumped
    assert "discriminative_alternatives" not in dumped
    assert "oracle" not in dumped


def test_validator_catches_non_discriminative_fixture_and_leakage(tmp_path: Path) -> None:
    fix = tmp_path / "fixtures"
    fix.mkdir()
    # Non-discriminative: asc == desc because all rows equal
    (fix / "same.csv").write_text("k,v\nA,5\nA,5\n", encoding="utf-8")
    (fix / "eval.csv").write_text("k,v\nA,5\nA,5\n", encoding="utf-8")

    t_dev = BenchmarkTask(
        task_id="t1",
        partition="dev",
        domain="tabular",
        task_family="sort",
        template_id="tpl_sort",
        task_category="incompatible_trap",
        instruction="sort asc",
        fixture_relpath="same.csv",
        oracle=OracleSpec(
            operation="csv_sort_first",
            params={"by": "v", "descending": False, "numeric": True},
            expected_output={"k": "A", "v": "5"},
            expected_output_shape="record",
            discriminative_alternatives=[
                {"operation": "csv_sort_first", "params": {"by": "v", "descending": True, "numeric": True}}
            ],
        ),
    )
    # Leakage: identical SHA-256 and template_id in eval_heldout
    t_eval = t_dev.model_copy(
        update={
            "task_id": "t2",
            "partition": "eval_heldout",
            "fixture_relpath": "eval.csv",
        }
    )
    report = validate_benchmark_integrity([t_dev, t_eval], fix)
    assert not report.passed
    assert any("Non-discriminative" in e for e in report.errors)
    assert any("SHA-256 leakage" in e for e in report.errors)
    assert any("Template leakage" in e for e in report.errors)


def test_independent_oracle_scoring_shapes() -> None:
    t = BenchmarkTask(
        task_id="t_shape",
        partition="dev",
        domain="tabular",
        task_family="agg",
        template_id="tpl",
        task_category="novel_supported",
        instruction="sum",
        fixture_relpath="x.csv",
        oracle=OracleSpec(
            operation="csv_aggregate",
            expected_action="execute",
            expected_output={"sum": 10.0},
            expected_output_shape="mapping",
        ),
    )
    # Wrong shape (rows instead of mapping) fails even if numeric value present
    s_bad = score_attempt(t, TerminalStatus.COMPLETED, [{"sum": 10.0}], actual_output_type="rows")
    assert s_bad.correct is False
    assert s_bad.oracle_status == "scored_shape_mismatch"

    s_ok = score_attempt(t, TerminalStatus.COMPLETED, {"sum": 10.0}, actual_output_type="mapping")
    assert s_ok.correct is True
