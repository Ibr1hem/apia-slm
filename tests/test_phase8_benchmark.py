"""Phase 8 Tier 600 held-out benchmark generator integrity tests (in tmp_path only)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from benchmark.phase8_heldout import create_phase8_heldout_benchmark


def test_phase8_tier600_allocation_and_integrity(tmp_path: Path) -> None:
    acq_path, eval_path, acq, ev, manifest = create_phase8_heldout_benchmark(tmp_path, seed=20261129)
    assert acq_path.exists() and eval_path.exists()
    assert len(acq) == 48
    assert len(ev) == 600
    assert manifest["supported_count"] == 520
    assert manifest["control_count"] == 80
    assert manifest["integrity_passed"] is True, manifest["integrity_errors"]
    assert manifest["template_cluster_count"] >= 60

    cats = manifest["category_counts"]
    assert cats == {"A": 80, "B": 110, "C": 100, "D": 90, "E": 100, "F": 80, "G": 40}

    f_tasks = [t for t in ev if t.template_id.startswith("cat_F_")]
    assert len(f_tasks) == 80
    assert Counter(t.task_family for t in f_tasks) == {
        "invalid_request": 30,
        "ambiguous_request": 20,
        "unsupported_request": 30,
    }


def test_save_skill_bumps_version_on_same_skill_id_different_content(tmp_path: Path) -> None:
    from apia.contracts import (
        ArtifactKind,
        DataEnvelopeType,
        OperationalSignature,
        PlanStep,
        SkillIR,
        SkillStatus,
    )
    from apia.memory.store import ProceduralMemoryStore

    store = ProceduralMemoryStore(tmp_path / "mem.sqlite")
    sig = OperationalSignature(
        signature_id="abcd1234abcd1234",
        operation_family="csv_aggregate",
        input_artifact_kind=ArtifactKind.CSV,
        output_type=DataEnvelopeType.SCALAR,
        tool_sequence=["read_csv"],
    )
    sk1 = SkillIR(
        skill_id="sk_csv_aggregate_abcd1234",
        version=1,
        signature=sig,
        operation_signature="csv_aggregate",
        description="Compute sum of amount",
        canonical_instruction="Compute sum of amount",
        input_artifact_kind=ArtifactKind.CSV,
        output_type=DataEnvelopeType.SCALAR,
        steps=[PlanStep(tool="read_csv", args={"path": "$input_path"})],
        status=SkillStatus.VERIFIED,
    )
    stored1, dup1 = store.save_skill(sk1)
    assert stored1.version == 1 and dup1 is False

    # Same skill_id + version=1 but different content must bump to version=2 instead of IntegrityError
    sk2 = sk1.model_copy(update={"preconditions": ["non_empty_csv"]})
    stored2, dup2 = store.save_skill(sk2)
    assert stored2.version == 2 and dup2 is False
    assert store.get_skill(sk1.skill_id, version=1) is not None
    assert store.get_skill(sk1.skill_id, version=2) is not None
