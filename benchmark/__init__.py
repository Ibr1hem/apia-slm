"""Independent benchmark package."""

from benchmark.oracle.independent_oracle import (
    classify_qualification_failure,
    compute_reference_output,
    score_attempt,
)
from benchmark.phase4_dev import create_phase4_dev_benchmark
from benchmark.phase5_dev import create_phase5_dev_benchmark
from benchmark.phase6_pilot import create_phase6_pilot_benchmark
from benchmark.pilot import create_dev_pilot_benchmark, load_benchmark_tasks
from benchmark.qualification import create_qualification_benchmark
from benchmark.schema import BenchmarkTask, OracleSpec
from benchmark.validator import BenchmarkValidationReport, validate_benchmark_integrity

__all__ = [
    "BenchmarkTask",
    "BenchmarkValidationReport",
    "OracleSpec",
    "classify_qualification_failure",
    "compute_reference_output",
    "create_dev_pilot_benchmark",
    "create_phase4_dev_benchmark",
    "create_phase5_dev_benchmark",
    "create_phase6_pilot_benchmark",
    "create_qualification_benchmark",
    "load_benchmark_tasks",
    "score_attempt",
    "validate_benchmark_integrity",
]
