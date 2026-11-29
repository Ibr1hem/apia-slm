"""Phase 6B pilot benchmark integrity tests (task counts, categories, fixture isolation, oracle coverage)."""

from __future__ import annotations

from collections import Counter

import pytest

from benchmark import create_phase6_pilot_benchmark


@pytest.fixture(scope="module")
def pilot(tmp_path_factory: pytest.TempPathFactory):
    """Materialize the Phase 6B benchmark once per test session."""
    root = tmp_path_factory.mktemp("p6b")
    acq_path, eval_path, online_path, acq, ev, online, manifest = create_phase6_pilot_benchmark(root)
    return acq_path, eval_path, online_path, acq, ev, online, manifest, root


# ---------------------------------------------------------------------------
# 1. Task counts
# ---------------------------------------------------------------------------


def test_acquisition_count(pilot):
    _, _, _, acq, _, _, _, _ = pilot
    assert len(acq) == 32, f"Expected 32 acquisition tasks, got {len(acq)}"


def test_eval_count(pilot):
    _, _, _, _, ev, _, _, _ = pilot
    assert len(ev) == 120, f"Expected 120 eval tasks, got {len(ev)}"


def test_online_count(pilot):
    _, _, _, _, _, online, _, _ = pilot
    assert len(online) == 20, f"Expected 20 online-stream tasks, got {len(online)}"


# ---------------------------------------------------------------------------
# 2. Benchmark integrity (hash isolation + discriminative alternatives)
# ---------------------------------------------------------------------------


def test_acq_eval_integrity_passed(pilot):
    _, _, _, _acq, _ev, _, manifest, _ = pilot
    errors = manifest["acq_eval_integrity_errors"]
    assert manifest["acq_eval_integrity_passed"] is True, f"Integrity errors: {errors}"


def test_online_integrity_passed(pilot):
    _, _, _, _, _, _, manifest, _ = pilot
    errors = manifest["online_integrity_errors"]
    assert manifest["online_integrity_passed"] is True, f"Integrity errors: {errors}"


# ---------------------------------------------------------------------------
# 3. Category coverage (A-G must all be present)
# ---------------------------------------------------------------------------


def test_eval_categories_present(pilot):
    _, _, _, _, ev, _, _, _ = pilot
    # Template IDs begin with cat_{letter}... prefix; extract letter from template_id
    letters = {t.template_id.split("_")[1] for t in ev}
    assert letters == {"A", "B", "C", "D", "E", "F", "G"}, f"Category letters: {letters}"


def test_eval_task_categories(pilot):
    _, _, _, _, _ev, _, manifest, _ = pilot
    tc = manifest["pilot_eval_task_categories"]
    # Every expected task_category must be present with at least 1 task
    expected_cats = {
        "exact_recurrence",
        "parameter_generalization",
        "paraphrase",
        "structural_variation",
        "novel_supported",
        "incompatible_trap",
        "invalid_unsupported",
        "ambiguous_request",
        "edge_case",
    }
    assert expected_cats <= set(tc.keys()), f"Missing categories: {expected_cats - set(tc.keys())}"
    # Spot-check explicit counts matching the design spec
    assert tc.get("exact_recurrence", 0) == 16   # Category A
    assert tc.get("novel_supported", 0) == 16     # Category D
    assert tc.get("edge_case", 0) == 8            # Category G


def test_eval_category_counts(pilot):
    _, _, _, _, ev, _, _, _ = pilot
    letter_counts = Counter(t.template_id.split("_")[1] for t in ev)
    assert letter_counts["A"] == 16
    assert letter_counts["B"] == 22
    assert letter_counts["C"] == 20
    assert letter_counts["D"] == 16
    assert letter_counts["E"] == 22
    assert letter_counts["F"] == 16
    assert letter_counts["G"] == 8


# ---------------------------------------------------------------------------
# 4. Partitions are correct
# ---------------------------------------------------------------------------


def test_acquisition_partition_label(pilot):
    _, _, _, acq, _, _, _, _ = pilot
    bad = [t.task_id for t in acq if t.partition != "acquisition"]
    assert not bad, f"Acquisition tasks with wrong partition: {bad}"


def test_eval_partition_label(pilot):
    _, _, _, _, ev, _, _, _ = pilot
    bad = [t.task_id for t in ev if t.partition != "dev"]
    assert not bad, f"Eval tasks with wrong partition: {bad}"


def test_online_partition_label(pilot):
    _, _, _, _, _, online, _, _ = pilot
    bad = [t.task_id for t in online if t.partition != "dev"]
    assert not bad, f"Online tasks with wrong partition: {bad}"


# ---------------------------------------------------------------------------
# 5. All task IDs are unique across acq + ev + online
# ---------------------------------------------------------------------------


def test_unique_task_ids(pilot):
    _, _, _, acq, ev, online, _, _ = pilot
    all_ids = [t.task_id for t in acq + ev + online]
    duplicates = [tid for tid, cnt in Counter(all_ids).items() if cnt > 1]
    assert not duplicates, f"Duplicate task IDs: {duplicates}"


# ---------------------------------------------------------------------------
# 6. JSONL output files exist and have correct line counts
# ---------------------------------------------------------------------------


def test_jsonl_files_created(pilot):
    acq_path, eval_path, online_path, acq, ev, online, _, _ = pilot
    assert acq_path.exists()
    assert eval_path.exists()
    assert online_path.exists()
    assert acq_path.read_text(encoding="utf-8").count("\n") == len(acq)
    assert eval_path.read_text(encoding="utf-8").count("\n") == len(ev)
    assert online_path.read_text(encoding="utf-8").count("\n") == len(online)


# ---------------------------------------------------------------------------
# 7. Manifest JSON file is written
# ---------------------------------------------------------------------------


def test_manifest_file(pilot):
    _, _, _, _, _, _, _manifest, root = pilot
    mf = root / "PILOT_BENCHMARK_MANIFEST.json"
    assert mf.exists()
    import json
    loaded = json.loads(mf.read_text(encoding="utf-8"))
    assert loaded["acquisition_count"] == 32
    assert loaded["pilot_eval_count"] == 120
    assert loaded["online_stream_count"] == 20
    assert loaded["eval_heldout_accessed"] is False


# ---------------------------------------------------------------------------
# 8. Acquisition tasks are all acquisition-only families (no eval fixture overlap)
# ---------------------------------------------------------------------------


def test_acquisition_fixture_disjoint_from_eval(pilot):
    _, _, _, acq, ev, _, _, _ = pilot
    acq_fixtures = {t.fixture_relpath for t in acq}
    eval_fixtures = {t.fixture_relpath for t in ev}
    # Acquisition fixtures all start with p6_acq_; eval fixtures all start with p6_eval_
    assert all(f.startswith("p6_acq_") for f in acq_fixtures), f"Non-acq fixture in acquisition set: {acq_fixtures}"
    assert all(f.startswith("p6_eval_") for f in eval_fixtures), f"Non-eval fixture in eval set: {eval_fixtures}"
    # They must be fully disjoint
    overlap = acq_fixtures & eval_fixtures
    assert not overlap, f"Fixture overlap: {overlap}"


# ---------------------------------------------------------------------------
# 9. Category F tasks have no expected_output (reject/clarify, not execute)
# ---------------------------------------------------------------------------


def test_category_f_no_expected_output(pilot):
    _, _, _, _, ev, _, _, _ = pilot
    cat_f = [t for t in ev if t.template_id.startswith("cat_F_")]
    assert len(cat_f) == 16
    for t in cat_f:
        assert t.oracle.expected_output is None, f"Cat F task {t.task_id} has expected_output"
        assert t.oracle.expected_action in {"reject", "clarify"}, (
            f"Cat F task {t.task_id} has unexpected action {t.oracle.expected_action}"
        )


# ---------------------------------------------------------------------------
# 10. All execute-tasks have non-None expected_output (oracle coverage)
# ---------------------------------------------------------------------------


def test_execute_tasks_have_expected_output(pilot):
    _, _, _, acq, ev, online, _, _ = pilot
    missing = [
        t.task_id
        for t in acq + ev + online
        if t.oracle.expected_action == "execute" and t.oracle.expected_output is None
    ]
    assert not missing, f"Execute tasks missing expected_output: {missing}"


# ---------------------------------------------------------------------------
# 11. Online stream structure: 20 tasks, 4 rounds of 5 each
# ---------------------------------------------------------------------------


def test_online_stream_structure(pilot):
    _, _, _, _, _, online, _, _ = pilot
    # Each round contributes 5 tasks (4 families + 1 control)
    assert len(online) == 20
    for i, t in enumerate(online):
        round_idx = i // 5 + 1
        assert f"p6_onl_{round_idx}_" in t.task_id, f"Unexpected task_id pattern: {t.task_id}"
