"""Automated integrity verification for the Phase 9 reproducibility package."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

P9_ROOT = Path(__file__).resolve().parents[1] / "runs" / "phase9_package"

REQUIRED_FILES = [
    "FINAL_TECHNICAL_REPORT.md",
    "FINAL_EXPERIMENT_COMPLETENESS_AUDIT.json",
    "PROTOCOL_DEVIATIONS.md",
    "RUN_REVISION_MANIFEST.csv",
    "BENCHMARK_INTEGRITY_AUDIT.json",
    "STATISTICAL_VALIDATION_REPORT.md",
    "FINAL_STATISTICAL_RESULTS.csv",
    "FINAL_ACQUISITION_RESULTS.csv",
    "FINAL_NATIVE_MEMORY_RESULTS.csv",
    "FINAL_BASELINE_COMPARISON.csv",
    "FINAL_SHARED_MEMORY_RESULTS.csv",
    "FINAL_RESOURCE_COMPARISON.csv",
    "FINAL_ONLINE_RESULTS.csv",
    "FINAL_LIFECYCLE_COSTS.csv",
    "FINAL_BREAK_EVEN_RESULTS.csv",
    "FINAL_ABLATION_RESULTS.csv",
    "FINAL_CPU_RESULTS.csv",
    "FINAL_SCALABILITY_RESULTS.csv",
    "FINAL_RELIABILITY_BREAKDOWN.csv",
    "METRIC_DEFINITIONS.md",
    "REPRODUCIBILITY_GUIDE.md",
    "CHECKSUMS.sha256",
]


def test_phase9_deliverables_and_checksums() -> None:
    for rel in REQUIRED_FILES:
        p = P9_ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty deliverable: {rel}"

    fig_dir = P9_ROOT / "figures"
    assert fig_dir.is_dir()
    svgs = list(fig_dir.glob("*.svg"))
    pdfs = list(fig_dir.glob("*.pdf"))
    pngs = list(fig_dir.glob("*.png"))
    assert len(svgs) == 18 and len(pdfs) == 18 and len(pngs) == 18

    # Verify corrected invalid vs unsupported control denominators
    with (P9_ROOT / "FINAL_RELIABILITY_BREAKDOWN.csv").open("r", encoding="utf-8") as f:
        rel_rows = list(csv.DictReader(f))
    assert len(rel_rows) == 38
    assert all(int(r["invalid_n"]) == 30 and int(r["unsupported_n"]) == 30 and int(r["ambiguous_n"]) == 20 for r in rel_rows)

    # Verify benchmark integrity & clustering audit
    bm = json.loads((P9_ROOT / "BENCHMARK_INTEGRITY_AUDIT.json").read_text(encoding="utf-8"))
    assert bm["checksum_match"] is True
    assert bm["acq_eval_fixture_overlap"] == []

    # Verify SHA-256 manifest
    lines = [ln.strip().split("  ", 1) for ln in (P9_ROOT / "CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 75
    for expected_hash, rel_path in lines:
        fp = P9_ROOT / rel_path
        assert fp.exists(), f"Checksummed file missing: {rel_path}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected_hash, f"Checksum mismatch on {rel_path}"
