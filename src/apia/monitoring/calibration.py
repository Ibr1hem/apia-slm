"""Controlled resource-monitoring calibration suite across intervals and workloads."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np

from apia.contracts import MonitoringScope
from apia.monitoring import ResourceMonitor


def _noop_workload(duration_s: float = 2.0) -> None:
    time.sleep(duration_s)


def _cpu_workload(duration_s: float = 2.0) -> float:
    deadline = time.perf_counter() + duration_s
    acc = 0.0
    i = 1
    while time.perf_counter() < deadline:
        for _ in range(10_000):
            acc += (i * 0.5) / (i + 1.0)
            i += 1
    return acc


def _mem_workload(size_mb: int = 128, cycles: int = 6) -> float:
    total = 0.0
    n = (size_mb * 1024 * 1024) // 8
    for _ in range(cycles):
        arr = np.ones(n, dtype=np.float64)
        arr *= 1.5
        total += float(arr[0])
        del arr
    return total


def run_controlled_calibration(
    out_dir: Path,
    intervals_ms: list[int] | None = None,
    repetitions: int = 2,
    include_real_inference_model: str | None = None,
) -> Path:
    """Measure monitor startup/shutdown and steady-state overhead across intervals & workloads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    intervals = intervals_ms or [0, 50, 100, 250, 500]
    rows: list[dict[str, Any]] = []

    workloads: list[tuple[str, Any]] = [
        ("noop", lambda: _noop_workload(2.0)),
        ("cpu_burn", lambda: _cpu_workload(2.0)),
        ("mem_alloc", lambda: _mem_workload(128, 6)),
    ]
    if include_real_inference_model:
        from apia.contracts import InferenceConfig, InferenceRequest
        from apia.inference import OllamaProvider

        prov = OllamaProvider()
        inf_req = InferenceRequest(
            purpose="plan",
            config=InferenceConfig(
                model_tag=include_real_inference_model,
                num_ctx=4096,
                num_predict=64,
                think=False,
                keep_alive="10m",
            ),
            user_prompt='Return JSON: {"action":"reject","steps":[],"reason":"cal"}',
        )
        # Pre-warm once outside calibration loop
        prov.generate(inf_req)
        workloads.append(("real_inference", lambda: [prov.generate(inf_req) for _ in range(3)]))

    baselines: dict[str, list[float]] = {}
    for w_name, fn in workloads:
        w_times: list[float] = []
        for rep in range(1, repetitions + 1):
            t0 = time.perf_counter()
            fn()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            w_times.append(dt_ms)
            rows.append(
                {
                    "workload": w_name,
                    "interval_ms": 0,
                    "repetition": rep,
                    "wall_ms": round(dt_ms, 2),
                    "startup_shutdown_overhead_ms": 0.0,
                    "steady_state_overhead_pct": 0.0,
                    "sample_count": 0,
                    "actual_hz": 0.0,
                    "missed_samples": 0,
                    "tracked_cpu_time_s": None,
                    "sys_cpu_avg_pct": None,
                    "ram_peak_mb": None,
                    "vram_peak_mb": None,
                    "gross_gpu_energy_j": None,
                    "integration_gpu_energy_j": None,
                    "energy_method": "disabled",
                }
            )
        baselines[w_name] = w_times

    for iv in [x for x in intervals if x > 0]:
        mon = ResourceMonitor(sampling_interval_ms=iv, enable_gpu=True)
        try:
            ss_times: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                with mon.monitor_session(scope=MonitoringScope.BLOCK, block_id=f"cal_ss_{iv}"):
                    pass
                ss_times.append((time.perf_counter() - t0) * 1000.0)
            startup_shutdown_ms = sum(ss_times) / len(ss_times)

            for w_name, fn in workloads:
                base_mean_ms = sum(baselines[w_name]) / len(baselines[w_name])
                idle_w = mon.measure_idle_gpu_power(duration_s=0.5)
                for rep in range(1, repetitions + 1):
                    t0 = time.perf_counter()
                    with mon.monitor_session(
                        scope=MonitoringScope.BLOCK,
                        block_id=f"cal_{w_name}_{iv}_{rep}",
                        idle_power_w=idle_w,
                    ) as sess:
                        fn()
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    res = sess.build_measurement()
                    steady_ms = max(0.0, wall_ms - startup_shutdown_ms)
                    overhead_pct = ((steady_ms - base_mean_ms) / base_mean_ms) * 100.0 if base_mean_ms > 0 else 0.0
                    rows.append(
                        {
                            "workload": w_name,
                            "interval_ms": iv,
                            "repetition": rep,
                            "wall_ms": round(wall_ms, 2),
                            "startup_shutdown_overhead_ms": round(startup_shutdown_ms, 2),
                            "steady_state_overhead_pct": round(overhead_pct, 2),
                            "sample_count": res.actual_sample_count,
                            "actual_hz": round(res.actual_sampling_hz or 0.0, 2),
                            "missed_samples": res.missed_samples,
                            "tracked_cpu_time_s": round(res.cpu.tracked_total_cpu_time_s, 4)
                            if res.cpu.tracked_total_cpu_time_s is not None
                            else None,
                            "sys_cpu_avg_pct": round(res.cpu.system_cpu_pct_avg, 2)
                            if res.cpu.system_cpu_pct_avg is not None
                            else None,
                            "ram_peak_mb": round(res.ram.system_used_peak_sampled_mb, 2)
                            if res.ram.system_used_peak_sampled_mb is not None
                            else None,
                            "vram_peak_mb": round(res.vram.peak_sampled_vram_used_mb, 2)
                            if res.vram.peak_sampled_vram_used_mb is not None
                            else None,
                            "gross_gpu_energy_j": round(res.energy.gross_gpu_energy_j, 4)
                            if res.energy.gross_gpu_energy_j is not None
                            else None,
                            "integration_gpu_energy_j": round(res.energy.integration_fallback_energy_j, 4)
                            if res.energy.integration_fallback_energy_j is not None
                            else None,
                            "energy_method": res.energy.method.value,
                        }
                    )
        finally:
            mon.close()

    csv_path = out_dir / "MONITORING_CALIBRATION.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return csv_path
