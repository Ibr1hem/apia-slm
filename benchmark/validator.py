"""Benchmark integrity, anti-leakage, and discriminative fixture validators."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from benchmark.oracle.independent_oracle import _values_equal, compute_reference_output
from benchmark.schema import BenchmarkTask


@dataclass
class BenchmarkValidationReport:
    """Result of validating partition isolation and discriminative fixture strength."""

    passed: bool
    task_count: int
    errors: list[str] = field(default_factory=list)


def validate_benchmark_integrity(
    tasks: list[BenchmarkTask],
    fixtures_root: Path,
) -> BenchmarkValidationReport:
    """Verify zero cross-partition leakage and non-colliding discriminative fixtures."""
    errors: list[str] = []
    seen_ids: set[str] = set()

    by_partition_templates: dict[str, set[str]] = {}
    by_partition_fixtures: dict[str, set[str]] = {}
    by_partition_instructions: dict[str, set[str]] = {}

    for t in tasks:
        if t.task_id in seen_ids:
            errors.append(f"Duplicate task_id: {t.task_id}")
        seen_ids.add(t.task_id)

        fpath = (fixtures_root / t.fixture_relpath).resolve()
        if not fpath.exists():
            errors.append(f"Missing fixture for {t.task_id}: {fpath}")
            continue
        fhash = hashlib.sha256(fpath.read_bytes()).hexdigest()

        by_partition_templates.setdefault(t.partition, set()).add(t.template_id)
        by_partition_fixtures.setdefault(t.partition, set()).add(fhash)
        by_partition_instructions.setdefault(t.partition, set()).add(t.instruction.strip().lower())

        # Discriminative checks: incorrect operations must NOT yield identical outputs
        if t.oracle.expected_action == "execute":
            ref = compute_reference_output(fpath, t.oracle.operation, t.oracle.params)
            if not _values_equal(t.oracle.expected_output, ref):
                errors.append(f"Oracle mismatch for {t.task_id}: stored expected_output != recomputed reference")

            for alt_idx, alt in enumerate(t.oracle.discriminative_alternatives):
                alt_op = alt.get("operation", t.oracle.operation)
                alt_params = alt.get("params", {})
                alt_out = compute_reference_output(fpath, alt_op, alt_params)
                if _values_equal(ref, alt_out):
                    errors.append(
                        f"Non-discriminative fixture on {t.task_id} (alt {alt_idx}): "
                        f"incompatible {alt_op}({alt_params}) produced identical output {alt_out!r}"
                    )

    # Check partition isolation between eval_heldout and non-eval partitions
    non_eval = [p for p in by_partition_fixtures if p != "eval_heldout"]
    if "eval_heldout" in by_partition_fixtures:
        eval_hashes = by_partition_fixtures["eval_heldout"]
        eval_tpls = by_partition_templates["eval_heldout"]
        eval_inst = by_partition_instructions["eval_heldout"]
        for p in non_eval:
            shared_h = eval_hashes & by_partition_fixtures[p]
            if shared_h:
                errors.append(f"Fixture SHA-256 leakage between {p} and eval_heldout: {len(shared_h)} files")
            shared_t = eval_tpls & by_partition_templates[p]
            if shared_t:
                errors.append(f"Template leakage between {p} and eval_heldout: {sorted(shared_t)}")
            shared_i = eval_inst & by_partition_instructions[p]
            if shared_i:
                errors.append(f"Instruction leakage between {p} and eval_heldout: {len(shared_i)} items")

    # Also check acquisition vs dev fixture hash overlap
    if "acquisition" in by_partition_fixtures and "dev" in by_partition_fixtures:
        acq_dev = by_partition_fixtures["acquisition"] & by_partition_fixtures["dev"]
        if acq_dev:
            errors.append(f"Fixture SHA-256 leakage between acquisition and dev: {len(acq_dev)} files")

    return BenchmarkValidationReport(
        passed=len(errors) == 0,
        task_count=len(tasks),
        errors=errors,
    )
