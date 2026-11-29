"""Build and verify the complete APIA-SLM research evidence ZIP archive."""

from __future__ import annotations

import csv
import hashlib
import io
import subprocess
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_ZIP = Path(r"<ARCHIVE_OUTPUT>/APIA-SLM_Complete_Research_Evidence.zip")

INCLUDE_DIRS = [
    "runs/phase9_package",
    "runs/phase8_heldout",
    "runs/phase7_prep",
    "runs/phase6_pilot",
    "runs/phase6_audit",
    "runs/phase6_6a",
    "runs/phase5_dev",
    "runs/phase4_real_dev",
    "runs/calibration",
    "runs/calibration_phase4",
    "runs/dev_pilot_b1_mock_20261127T231740Z_13bace",
    "runs/dev_pilot_b1_mock_20261127T232021Z_bd33e9",
    "runs/dev_pilot_benchmark",
    "runs/embedding_qual_20261128T131321Z",
    "runs/qualification_20261128T130703Z",
    "runs/qualification_20261128T130758Z",
    "runs/qualification_20261128T131721Z",
    "runs/smoke_20261128T130940Z",
    "runs/smoke_20261128T131501Z",
    "src",
    "analysis",
    "benchmark",
    "experiments",
    "configs",
    "scripts",
    "tests",
    "docs",
]

INCLUDE_ROOT_FILES = [
    "README.md",
    "pyproject.toml",
    "requirements.lock",
    ".gitignore",
]

EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".hypothesis",
    ".venv",
    ".git",
    "apia_slm.egg-info",
}

EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tmp", ".bak"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_phase9_checksums() -> int:
    p9 = REPO_ROOT / "runs" / "phase9_package"
    lines = [
        ln.strip().split("  ", 1)
        for ln in (p9 / "CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for expected, rel in lines:
        fp = p9 / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing Phase 9 checksummed file: {rel}")
        actual = _sha256_file(fp)
        if actual != expected:
            raise ValueError(f"Checksum mismatch on {rel}: {actual} != {expected}")
    return len(lines)


def _should_exclude(path: Path) -> bool:
    if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
        return True
    return path.suffix.lower() in EXCLUDE_SUFFIXES


def _collect_files() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    seen_arc: set[str] = set()
    for rel_file in INCLUDE_ROOT_FILES:
        fp = REPO_ROOT / rel_file
        if fp.is_file():
            items.append((fp, rel_file))
            seen_arc.add(rel_file)
    for rel_dir in INCLUDE_DIRS:
        dpath = REPO_ROOT / rel_dir
        if not dpath.is_dir():
            continue
        for fp in sorted(dpath.rglob("*")):
            if not fp.is_file() or _should_exclude(fp):
                continue
            arc = fp.relative_to(REPO_ROOT).as_posix()
            if arc not in seen_arc:
                items.append((fp, arc))
                seen_arc.add(arc)
    return items


def _build_archive_index(git_head: str, p9_checked: int) -> str:
    return f"""# APIA-SLM Complete Research Evidence Archive

**Generated:** {datetime.now(UTC).isoformat()}
**Repository HEAD:** `{git_head}`
**Phase 9 Checksums Validated:** `{p9_checked}` files verified

## 1. Directory Structure
- `runs/phase9_package/` — **Final Research Package**: audited statistical results, E1-E8 CSV tables, completeness & benchmark integrity audits, protocol deviations, metric definitions, reproducibility metadata (`reproducibility/`), all 18 figures in SVG/PDF/PNG (`figures/`), and `CHECKSUMS.sha256`.
- `runs/phase8_heldout/` — **Final Held-Out Experimental Evidence (Tier 600, seed `20261129`)**: frozen benchmark & fixtures (`benchmark/`, `fixtures/`), 5-model native acquisition (`acquisition/`), raw execution & resource traces (`e1_runs/`, `e2_runs/`, `e3_runs/`, `e5_runs/`, `e6_runs/`, `e7_runs/`, `e8_scalability/`), and Phase 8 JSON summaries (`E1_SUMMARIES.json`-`E8_SCALABILITY_POLLUTION.json`).
- `runs/phase4_real_dev/`, `runs/phase5_dev/`, `runs/phase6_6a/`, `runs/phase6_pilot/`, `runs/phase6_audit/`, `runs/phase7_prep/`, `runs/calibration*`, `runs/qualification*`, `runs/smoke*` — **Development Evidence (Phases 2-7)**: clearly separated from final held-out evidence.
- `src/`, `analysis/`, `benchmark/`, `experiments/`, `configs/`, `scripts/`, `tests/`, `docs/` — **Frozen Source Code, Statistical/Figure Scripts, Benchmark Generator, Tests, and Phase 7 Protocol Docs**.
- `README.md`, `pyproject.toml`, `requirements.lock`, `.gitignore` — **Project Metadata and Dependency Lockfile**.
- `ARCHIVE_MANIFEST.csv` — **Complete File Manifest** with byte sizes and SHA-256 checksums for every archived file.

## 2. Primary Scientific Results & Raw Evidence
- **Primary Audited Results:** `runs/phase9_package/FINAL_TECHNICAL_REPORT.md`, `runs/phase9_package/STATISTICAL_VALIDATION_REPORT.md`, `runs/phase9_package/FINAL_STATISTICAL_RESULTS.csv`, and `runs/phase9_package/FINAL_*_RESULTS.csv`.
- **Raw Execution & Resource Evidence:** `runs/phase8_heldout/e*_runs/*/RAW_RUNS.jsonl`, `BLOCK_RESOURCES.jsonl`, `MANIFEST.json`, `checkpoints.sqlite`, and `runs/phase8_heldout/acquisition/*/ledger/ACQUISITION_LEDGER.jsonl`.

## 3. Reproduction Scripts
- `analysis/phase9/audit_and_export.py` — Recomputes all Phase 9 audits, cluster-aware statistics, and CSV exports from `runs/phase8_heldout/`.
- `analysis/phase9/generate_figures.py` — Regenerates all 18 SVG/PDF/PNG figures from `runs/phase9_package/*.csv`.
- `analysis/phase9/generate_docs_and_package.py` — Regenerates Phase 9 reports, reproducibility metadata, and `CHECKSUMS.sha256`.
- `tests/test_phase9_package.py` — Automated integrity test suite for the Phase 9 package.

## 4. Known Missing or Divergent Evidence
- Shared-memory `B5_STRUCTURAL` in `E3` and matched native `B6_DET`/`B6_SLM` baselines for `lfm3_1.7b`, `qwen3.5_2b`, and `granite4.2_3b` were not executed.
- In `E7`, language models (`lfm3:1.7b-q4_K_M`, `qwen3.5:2b-q4_K_M`) were verified CPU-only (`size_vram_bytes=0`), while `embeddinggemma-2:270m` remained GPU-resident (`380,496,772` bytes VRAM).
- In `E5`, `29/40` runs completed under `7ed66f8` prior to the `save_skill` fix (`e3085b2`); crashed `p8_e5_rec75_rev_r1_b6` was cleared and rerun cleanly under `e3085b2`.
- Excluded from archive: `.venv/`, Ollama model weights/blobs, Python caches (`__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.hypothesis/`), `.git/`, and unrelated manuscript/draft folders.
"""


def main() -> None:
    p9_checked = _verify_phase9_checksums()
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    files = _collect_files()

    manifest_buf = io.StringIO()
    writer = csv.DictWriter(manifest_buf, fieldnames=["archive_path", "bytes", "sha256"])
    writer.writeheader()

    uncompressed_total = 0
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp, arc in files:
            data = fp.read_bytes()
            uncompressed_total += len(data)
            writer.writerow({"archive_path": arc, "bytes": len(data), "sha256": _sha256_bytes(data)})
            zf.writestr(arc, data)

        index_bytes = _build_archive_index(git_head, p9_checked).encode("utf-8")
        uncompressed_total += len(index_bytes)
        writer.writerow({"archive_path": "ARCHIVE_INDEX.md", "bytes": len(index_bytes), "sha256": _sha256_bytes(index_bytes)})
        zf.writestr("ARCHIVE_INDEX.md", index_bytes)

        manifest_bytes = manifest_buf.getvalue().encode("utf-8")
        uncompressed_total += len(manifest_bytes)
        zf.writestr("ARCHIVE_MANIFEST.csv", manifest_bytes)

    total_files = len(files) + 2

    # Integrity verification: open, testzip CRC check, and extract sample to tempdir
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC check failed on: {bad}")
        names = set(zf.namelist())
        for req in ("ARCHIVE_INDEX.md", "ARCHIVE_MANIFEST.csv", "runs/phase9_package/CHECKSUMS.sha256", "runs/phase8_heldout/PHASE8_FINAL_REPORT.md"):
            if req not in names:
                raise RuntimeError(f"Required archive entry missing: {req}")
        with tempfile.TemporaryDirectory() as tmp:
            zf.extract("runs/phase9_package/FINAL_TECHNICAL_REPORT.md", tmp)
            zf.extract("ARCHIVE_INDEX.md", tmp)

    zip_bytes = OUT_ZIP.stat().st_size
    zip_sha256 = _sha256_file(OUT_ZIP)
    print(
        f"ARCHIVE_OK\n"
        f"path={OUT_ZIP}\n"
        f"compressed_bytes={zip_bytes}\n"
        f"uncompressed_bytes={uncompressed_total}\n"
        f"total_files={total_files}\n"
        f"sha256={zip_sha256}\n"
        f"phase9_checksums_verified={p9_checked}"
    )


if __name__ == "__main__":
    main()
