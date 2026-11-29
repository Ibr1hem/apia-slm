"""Multi-gate readiness and preflight verification (non-generative)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

from apia.contracts import APPROVED_EMBEDDING_MODEL, APPROVED_LANGUAGE_MODELS
from apia.inference import OllamaProvider
from apia.monitoring import check_disk_budget, detect_monitoring_capabilities


def check_active_downloads(blob_dir: Path | None = None) -> tuple[bool, list[str]]:
    """Detect partial Ollama blob files or active pull processes."""
    reasons: list[str] = []
    bdir = blob_dir or Path(os.path.expanduser("~/.ollama/models/blobs"))
    if bdir.is_dir():
        partials = [f.name for f in bdir.iterdir() if f.is_file() and "partial" in f.name]
        if partials:
            reasons.append(f"Partial Ollama blobs present: {len(partials)}")
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if "ollama" in name and "pull" in cmd:
                reasons.append(f"Active ollama pull process (pid={proc.info['pid']})")
        except Exception:
            continue
    return (len(reasons) > 0), reasons


def run_preflight(
    repo_root: Path | None = None,
    run_offline_tests: bool = False,
    calibration_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate granular readiness gates without running generative inference."""
    root = (repo_root or Path(".")).resolve()
    caps = detect_monitoring_capabilities()
    free_gb, disk_state = check_disk_budget(root)
    vm = psutil.virtual_memory()
    avail_ram_gb = round(vm.available / 1e9, 2)
    cpu_idle_pct = psutil.cpu_percent(interval=0.25)

    downloads_active, download_reasons = check_active_downloads()

    prov = OllamaProvider()
    ollama_ok, ollama_err = prov.health_check()
    installed_entries = prov.list_models(include_show=True) if ollama_ok else []
    installed_map = {e.name: e for e in installed_entries}
    resident = prov.get_residency() if ollama_ok else []

    lm_readiness: dict[str, dict[str, Any]] = {}
    for m in APPROVED_LANGUAGE_MODELS:
        entry = installed_map.get(m)
        lm_readiness[m] = {
            "installed": entry is not None,
            "digest": entry.digest if entry else None,
            "exact_parameter_count": entry.exact_parameter_count if entry else None,
            "capabilities": entry.capabilities if entry else [],
            "ready_for_qualification": bool(
                entry is not None
                and ollama_ok
                and not downloads_active
                and disk_state != "abort"
                and caps["nvml_available"]
            ),
        }

    emb_entry = installed_map.get(APPROVED_EMBEDDING_MODEL)
    emb_ready = bool(
        emb_entry is not None
        and ollama_ok
        and not downloads_active
        and disk_state != "abort"
        and caps["nvml_available"]
    )

    offline_impl_ready = (root / "src" / "apia" / "cli.py").exists() and (
        root / "benchmark" / "qualification.py"
    ).exists()

    tests_ok: bool | None = None
    if run_offline_tests:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
        )
        tests_ok = proc.returncode == 0

    cal_path = calibration_csv_path or (root / "runs" / "calibration" / "MONITORING_CALIBRATION.csv")
    cal_ready = cal_path.exists()

    all_lms_ready = all(v["ready_for_qualification"] for v in lm_readiness.values())
    complete_qual_ready = bool(
        offline_impl_ready
        and ollama_ok
        and all_lms_ready
        and emb_ready
        and not downloads_active
        and caps["psutil_available"]
        and caps["nvml_available"]
        and disk_state != "abort"
        and cpu_idle_pct < 40.0
    )

    blockers: list[str] = []
    if not offline_impl_ready:
        blockers.append("Qualification benchmark module missing")
    if not ollama_ok:
        blockers.append(f"Ollama unreachable: {ollama_err}")
    if downloads_active:
        blockers.extend(download_reasons)
    missing_lms = [m for m, info in lm_readiness.items() if not info["installed"]]
    if missing_lms:
        blockers.append(f"Missing language models: {missing_lms}")
    if emb_entry is None:
        blockers.append(f"Missing embedding model: {APPROVED_EMBEDDING_MODEL}")
    if disk_state == "abort":
        blockers.append(f"Disk space below abort threshold: {free_gb:.2f} GB")
    if not caps["nvml_available"]:
        blockers.append(f"NVML unavailable: {caps['nvml_error']}")

    return {
        "offline_implementation_ready": offline_impl_ready,
        "infrastructure_tests_passed": tests_ok,
        "monitoring_calibration_ready": cal_ready,
        "ollama_reachable": ollama_ok,
        "downloads_active": downloads_active,
        "download_reasons": download_reasons,
        "cpu_idle_pct": cpu_idle_pct,
        "available_ram_gb": avail_ram_gb,
        "disk_free_gb": round(free_gb, 2),
        "disk_status": disk_state,
        "nvml_available": caps["nvml_available"],
        "cumulative_energy_supported": caps["cumulative_energy_supported"],
        "individual_lm_ready": lm_readiness,
        "embedding_model_ready": emb_ready,
        "resident_models": [r.__dict__ for r in resident],
        "complete_qualification_ready": complete_qual_ready,
        "blockers": blockers,
    }
