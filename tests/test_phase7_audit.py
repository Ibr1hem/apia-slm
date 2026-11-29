"""Phase 7 technical audit tests: exact cache canonicalization, ablation switches, and statistics."""

from __future__ import annotations

from pathlib import Path

from analysis.statistics import (
    cluster_bootstrap_ci,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    non_inferiority_paired_test,
    paired_difference_ci,
    paired_discordance_table,
    required_paired_sample_size,
)
from apia.baselines import B2ExactCacheRunner, PlanCacheStore, canonicalize_instruction_for_exact_cache
from apia.contracts import (
    ArtifactKind,
    BindingMode,
    ColumnSchema,
    ExecutionPlan,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    InferenceConfig,
    InputArtifact,
    PlanStep,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import MockInferenceProvider
from apia.planner import StructuredPlanner
from experiments import ExperimentRunner


def _csv_art(filename: str, cols: list[str]) -> InputArtifact:
    return InputArtifact(
        artifact_id=f"art_{filename}",
        filename=filename,
        kind=ArtifactKind.CSV,
        size_bytes=128,
        sha256="a" * 64,
        row_count=5,
        columns=[ColumnSchema(name=c, inferred_type="numeric" if c != "dept" else "string") for c in cols],
    )


# ---------------------------------------------------------------------------
# Section 5: Exact Cache Canonicalization & Regression Tests
# ---------------------------------------------------------------------------


def test_exact_cache_canonicalization_and_collision_guards(tmp_path: Path) -> None:
    store = PlanCacheStore(tmp_path / "cache.sqlite")
    ex = DeterministicExecutor()
    planner = StructuredPlanner(MockInferenceProvider(), ex.validator)

    acq_art = _csv_art("acq_orders.csv", ["dept", "revenue"])
    cached_plan = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "acq_orders.csv"}),
            PlanStep(tool="aggregate", args={"value": "revenue", "metric": "sum"}),
        ]
    )
    store.save_entry(
        entry_id="e1",
        task_id="t_acq",
        instruction="Compute the sum of revenue in acq_orders.csv.",
        artifact_kind=ArtifactKind.CSV,
        artifact_summary=acq_art,
        plan=cached_plan,
        source_model_tag="mock",
    )

    # 1. Identical request and artifact reference
    h1 = store.lookup_exact("Compute the sum of revenue in acq_orders.csv.", ArtifactKind.CSV, "acq_orders.csv")
    assert len(h1) == 1

    # 2. Identical procedure with different input filename
    h2 = store.lookup_exact("Compute the sum of revenue in eval_shipments.csv.", ArtifactKind.CSV, "eval_shipments.csv")
    assert len(h2) == 1

    # 3. Different requested column -> MUST miss
    assert store.lookup_exact("Compute the sum of freight_eur in eval_shipments.csv.", ArtifactKind.CSV, "eval_shipments.csv") == []

    # 4. Different aggregation function -> MUST miss
    assert store.lookup_exact("Compute the mean of revenue in eval_shipments.csv.", ArtifactKind.CSV, "eval_shipments.csv") == []

    # 5. Different sort directions -> MUST miss
    store.save_entry(
        entry_id="e_sort",
        task_id="t_sort",
        instruction="Sort rows in acq_orders.csv ascending by revenue and return the first record.",
        artifact_kind=ArtifactKind.CSV,
        artifact_summary=acq_art,
        plan=ExecutionPlan(steps=[PlanStep(tool="read_csv", args={"file": "acq_orders.csv"})]),
        source_model_tag="mock",
    )
    assert store.lookup_exact("Sort rows in eval_shipments.csv ascending by revenue and return the first record.", ArtifactKind.CSV, "eval_shipments.csv")
    assert store.lookup_exact("Sort rows in eval_shipments.csv descending by revenue and return the first record.", ArtifactKind.CSV, "eval_shipments.csv") == []

    # 6. Different output structures -> MUST miss
    assert store.lookup_exact("Compute the sum of revenue in eval_shipments.csv as a mapping.", ArtifactKind.CSV, "eval_shipments.csv") == []

    # 7. Multiple file references: only declared artifact is canonicalized, extra filename prevents false match
    k_multi = canonicalize_instruction_for_exact_cache("Compare eval_a.csv with other_b.csv.", "eval_a.csv")
    assert k_multi == "compare <artifact_file> with other_b.csv."

    # 8. Misleading cache-key collision guard: substring inside another filename must NOT be replaced
    k_sub = canonicalize_instruction_for_exact_cache("Compute the sum of revenue in my_acq_orders.csv.", "acq_orders.csv")
    assert "<artifact_file>" not in k_sub

    # End-to-end B2 strict hit across different filename on real CSV fixture
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "eval_shipments.csv").write_text("dept,revenue\na,10\nb,20\n", encoding="utf-8")
    b2_strict = B2ExactCacheRunner(store, ex, planner, allow_fallback=False)
    tr = b2_strict.run_task(
        TaskRequest(
            task_id="t_eval",
            instruction="Compute the sum of revenue in eval_shipments.csv.",
            artifact=_csv_art("eval_shipments.csv", ["dept", "revenue"]),
        ),
        ws,
        InferenceConfig(model_tag="mock"),
    )
    assert tr.outcome.status == TerminalStatus.COMPLETED
    assert tr.cache_hit is True
    assert tr.outcome.output_payload == {"sum": 30.0}


# ---------------------------------------------------------------------------
# Section 6: Controlled Ablation Switches
# ---------------------------------------------------------------------------


def test_ablation_config_switches_isolated(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="abl_switch_check",
        mode=ExperimentalMode.B6_APIA_SLM,
        regime=ExecutionRegime.ONLINE_ACQUISITION,
        binding_mode=BindingMode.HYBRID,
        model_tag="mock:p7",
        enable_exact_lookup=False,
        enable_semantic_retrieval=False,
        enable_parameter_generalization=False,
        enable_operational_compatibility=False,
        enable_acquisition_verification=False,
        benchmark_path="bm.jsonl",
        output_dir=str(tmp_path),
    )
    assert cfg.enable_exact_lookup is False
    assert cfg.enable_semantic_retrieval is False
    assert cfg.enable_parameter_generalization is False
    assert cfg.enable_operational_compatibility is False
    assert cfg.enable_acquisition_verification is False

    # Check ExperimentRunner preserves BindingMode.HYBRID even when enable_semantic_retrieval=False
    mock_prov = MockInferenceProvider()
    runner = ExperimentRunner(cfg, provider=mock_prov, repo_root=Path.cwd())
    assert runner._apia_engine is not None
    assert runner._apia_engine.binding_mode == BindingMode.HYBRID
    assert runner._apia_engine.disable_semantic is True
    assert runner._apia_engine.enable_exact_lookup is False
    assert runner._apia_engine.enable_parameter_generalization is False
    assert runner._apia_engine.enable_operational_compatibility is False
    assert runner._apia_engine.enable_acquisition_verification is False


# ---------------------------------------------------------------------------
# Section 12: Statistical Computation Infrastructure
# ---------------------------------------------------------------------------


def test_statistical_utilities() -> None:
    a = [True] * 80 + [False] * 24
    b = [True] * 78 + [False] * 2 + [True] * 6 + [False] * 18
    tab = paired_discordance_table(a, b)
    assert tab == {"n11": 78, "n10": 2, "n01": 6, "n00": 18, "n": 104}

    mc = mcnemar_exact_test(tab["n10"], tab["n01"])
    assert 0.0 < mc["exact_p_value"] <= 1.0

    ci = paired_difference_ci(a, b)
    assert ci["ci_low"] < ci["diff_b_minus_a"] < ci["ci_high"]

    ni = non_inferiority_paired_test(a, b, margin=0.05)
    assert ni["non_inferior"] is True

    cb = cluster_bootstrap_ci({"f1": [1.0, 0.0, 1.0], "f2": [1.0, 1.0], "f3": [0.0, 1.0]}, n_boot=200)
    assert 0.0 <= cb["ci_low"] <= cb["mean"] <= cb["ci_high"] <= 1.0

    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03])
    assert adj == [0.03, 0.06, 0.06]

    n_req = required_paired_sample_size(discordant_rate=0.08, expected_diff=0.0, margin=0.05, alpha=0.05, power=0.80)
    assert n_req > 50
