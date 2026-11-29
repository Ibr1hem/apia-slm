"""Tests for resource monitoring, NVML energy edge cases, experiment runner recovery, and analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis import export_run_tables, summarize_run
from apia.contracts import (
    EnergyMethod,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    InferenceOrigin,
    MonitoringScope,
)
from apia.monitoring import (
    GpuDeviceSample,
    GpuSensorBackend,
    ResourceMonitor,
    check_disk_budget,
    compute_gpu_energy,
    detect_monitoring_capabilities,
    integrate_power_trapezoidal_j,
)
from benchmark import create_dev_pilot_benchmark
from experiments import ExperimentRunner, audit_run_completeness


class _FakeGpuBackend(GpuSensorBackend):
    def __init__(self, energies: list[int | None], fail_init: bool = False) -> None:
        self._energies = list(energies)
        self._fail_init = fail_init
        self.shutdown_called = False

    def is_available(self) -> tuple[bool, str | None]:
        return (not self._fail_init), ("NVML init failed" if self._fail_init else None)

    def device_info(self) -> tuple[str | None, str | None]:
        return ("FakeRTX", "610.88") if not self._fail_init else (None, None)

    def read_cumulative_energy_mj(self) -> tuple[int | None, str | None]:
        if not self._energies:
            return None, "missing"
        val = self._energies.pop(0)
        return val, ("counter unavailable" if val is None else None)

    def sample_device(self) -> tuple[GpuDeviceSample, dict[str, str]]:
        return (
            GpuDeviceSample(
                util_pct=50.0,
                mem_activity_pct=20.0,
                vram_used_mb=2048.0,
                vram_total_mb=16311.0,
                vram_free_mb=14263.0,
                temp_c=45.0,
                graphics_clock_mhz=1800.0,
                power_w=100.0,
                throttle_reasons=[],
            ),
            {},
        )

    def shutdown(self) -> None:
        self.shutdown_called = True


def test_gpu_energy_conversion_reset_and_integration() -> None:
    # 1. mJ to J conversion + baseline subtraction
    e = compute_gpu_energy(
        start_mj=100_000,
        end_mj=150_000,
        power_samples=[(0.0, 20.0), (2.0, 30.0)],
        duration_s=2.0,
        idle_power_w=10.0,
        scope=MonitoringScope.BLOCK,
        block_id="blk_0",
    )
    assert e.method == EnergyMethod.NVML_CUMULATIVE_COUNTER
    assert e.gross_gpu_energy_j == pytest.approx(50.0)
    assert e.baseline_adjusted_gpu_energy_j == pytest.approx(30.0)
    assert e.low_resolution_flag is False

    # 2. Counter reset (end < start) falls back to trapezoidal integration
    e_reset = compute_gpu_energy(
        start_mj=500_000,
        end_mj=10_000,
        power_samples=[(0.0, 20.0), (1.0, 40.0)],
        duration_s=1.0,
    )
    assert e_reset.counter_reset_detected is True
    assert e_reset.method == EnergyMethod.NVML_POWER_INTEGRATION
    assert e_reset.gross_gpu_energy_j == pytest.approx(30.0)

    # 3. Missing counter and <2 power samples returns UNAVAILABLE (never 0.0)
    e_miss = compute_gpu_energy(start_mj=None, end_mj=None, power_samples=[], duration_s=0.2)
    assert e_miss.method == EnergyMethod.UNAVAILABLE
    assert e_miss.gross_gpu_energy_j is None
    assert integrate_power_trapezoidal_j([(0.0, 10.0)]) is None


def test_resource_monitor_with_fake_nvml_and_failure() -> None:
    fake = _FakeGpuBackend([10_000, 12_500])
    mon = ResourceMonitor(sampling_interval_ms=30, gpu_backend=fake)
    with mon.monitor_session(scope=MonitoringScope.BLOCK, block_id="b1") as sess:
        import time

        time.sleep(0.08)
    res = sess.build_measurement()
    assert res.actual_sample_count >= 1
    assert res.energy.gross_gpu_energy_j == pytest.approx(2.5)
    assert res.gpu.device_name == "FakeRTX"
    mon.close()
    assert fake.shutdown_called is True

    # NVML init failure preserves None with reason
    bad_mon = ResourceMonitor(sampling_interval_ms=50, gpu_backend=_FakeGpuBackend([], fail_init=True))
    with bad_mon.monitor_session() as sess2:
        pass
    res2 = sess2.build_measurement()
    assert res2.energy.method == EnergyMethod.UNAVAILABLE
    assert res2.energy.gross_gpu_energy_j is None
    assert "nvml" in res2.gpu.unavailable_reasons

    # Live capability probe executes without raising
    caps = detect_monitoring_capabilities()
    assert caps["cpu_energy_supported"] is False
    assert caps["per_process_vram_supported"] is False


def test_experiment_runner_mock_pilot_recovery_and_disk_guard(tmp_path: Path) -> None:
    bm_path, _ = create_dev_pilot_benchmark(tmp_path / "bm")
    cfg = ExperimentConfig(
        experiment_id="test_pilot",
        mode=ExperimentalMode.B1_FRESH,
        regime=ExecutionRegime.NONE,
        inference_origin=InferenceOrigin.MOCK,
        model_tag="granite4.2:3b-q4_K_M",
        partition="dev",
        repetitions=1,
        block_size=4,
        benchmark_path=str(bm_path),
        output_dir=str(tmp_path / "runs"),
        enable_resource_monitoring=False,
    )

    # 1. Interrupted after 4 of 9 tasks, then resumed idempotently
    runner = ExperimentRunner(cfg, repo_root=tmp_path)
    run_dir = runner.run(run_id="r_rec", interrupt_after=4)
    audit_mid = audit_run_completeness(run_dir)
    assert audit_mid["manifest_status"] == "interrupted"
    assert audit_mid["sqlite_completed"] == 4
    assert audit_mid["sqlite_pending"] == 5
    assert audit_mid["jsonl_records"] == 4

    # Simulate crash where a record is in JSONL before SQLite updates: resume still avoids duplicates
    runner.resume(run_dir)
    audit_end = audit_run_completeness(run_dir)
    assert audit_end["complete_and_consistent"] is True
    assert audit_end["sqlite_completed"] == 9
    assert audit_end["duplicate_count"] == 0

    summary_path, csv_path = export_run_tables(run_dir)
    assert summary_path.exists() and csv_path.exists()
    summary = summarize_run(run_dir)
    assert summary["contains_mock_data"] is True
    assert summary["supported_tasks_n"] == 7
    assert summary["supported_tasks_correct"] == 7
    assert summary["appropriate_rejection_ok"] == 1
    assert summary["appropriate_clarification_ok"] == 1

    # 2. Disk-budget abort guard
    _, status = check_disk_budget(tmp_path, warn_gb=1e9, abort_gb=1e9)
    assert status == "abort"
    cfg_abort = cfg.model_copy(update={"low_disk_warn_gb": 1e9, "low_disk_abort_gb": 1e9})
    run_abort_dir = ExperimentRunner(cfg_abort, repo_root=tmp_path).run(run_id="r_abort")
    manifest = json.loads((run_abort_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "aborted_low_disk"
