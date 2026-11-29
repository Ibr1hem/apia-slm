"""Resource monitoring subsystem: psutil CPU/RAM, NVIDIA NVML GPU/VRAM/Energy, disk guards."""

from __future__ import annotations

import itertools
import shutil
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apia.contracts import (
    CpuMetrics,
    EnergyMethod,
    GpuEnergyMetrics,
    GpuMetrics,
    MonitoringScope,
    RamMetrics,
    ResourceMeasurement,
    StorageMetrics,
    VramMetrics,
)


@dataclass(frozen=True)
class GpuDeviceSample:
    """Single device-level GPU sensor reading (None = unavailable)."""

    util_pct: float | None = None
    mem_activity_pct: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    temp_c: float | None = None
    graphics_clock_mhz: float | None = None
    power_w: float | None = None
    throttle_reasons: list[str] | None = None


class GpuSensorBackend(ABC):
    """Injectable GPU sensor interface for real NVML or deterministic unit-test fakes."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        """Return (available, unavailable_reason)."""

    @abstractmethod
    def device_info(self) -> tuple[str | None, str | None]:
        """Return (device_name, driver_version)."""

    @abstractmethod
    def read_cumulative_energy_mj(self) -> tuple[int | None, str | None]:
        """Return (cumulative_energy_millijoules, error_reason)."""

    @abstractmethod
    def sample_device(self) -> tuple[GpuDeviceSample, dict[str, str]]:
        """Sample GPU metrics and return per-field unavailable reasons."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release NVML resources safely."""


class RealNvmlBackend(GpuSensorBackend):
    """NVML hardware sensor backend via nvidia-ml-py (pynvml)."""

    def __init__(self, device_index: int = 0) -> None:
        self._device_index = device_index
        self._pynvml: Any = None
        self._handle: Any = None
        self._init_error: str | None = None
        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
            self._pynvml = pynvml
        except Exception as exc:
            self._init_error = f"NVML init failed: {exc}"
            self._pynvml = None
            self._handle = None

    def is_available(self) -> tuple[bool, str | None]:
        return (self._handle is not None), self._init_error

    def device_info(self) -> tuple[str | None, str | None]:
        if self._handle is None or self._pynvml is None:
            return None, None
        try:
            name = self._pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            drv = self._pynvml.nvmlSystemGetDriverVersion()
            if isinstance(drv, bytes):
                drv = drv.decode("utf-8", errors="replace")
            return str(name), str(drv)
        except Exception:
            return None, None

    def read_cumulative_energy_mj(self) -> tuple[int | None, str | None]:
        if self._handle is None or self._pynvml is None:
            return None, self._init_error or "NVML unavailable"
        try:
            mj = int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
            return mj, None
        except Exception as exc:
            return None, f"Cumulative energy counter error: {exc}"

    def sample_device(self) -> tuple[GpuDeviceSample, dict[str, str]]:
        if self._handle is None or self._pynvml is None:
            return GpuDeviceSample(), {"nvml": self._init_error or "NVML unavailable"}
        nv = self._pynvml
        h = self._handle
        reasons: dict[str, str] = {}

        util_gpu: float | None = None
        util_mem: float | None = None
        try:
            u = nv.nvmlDeviceGetUtilizationRates(h)
            util_gpu = float(u.gpu)
            util_mem = float(u.memory)
        except Exception as exc:
            reasons["utilization"] = str(exc)

        v_used = v_total = v_free = None
        try:
            mem = nv.nvmlDeviceGetMemoryInfo(h)
            v_total = float(mem.total) / (1024 * 1024)
            v_used = float(mem.used) / (1024 * 1024)
            v_free = float(mem.free) / (1024 * 1024)
        except Exception as exc:
            reasons["vram"] = str(exc)

        temp_c: float | None = None
        try:
            temp_c = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
        except Exception as exc:
            reasons["temperature"] = str(exc)

        gfx_clk: float | None = None
        try:
            gfx_clk = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_GRAPHICS))
        except Exception as exc:
            reasons["clocks"] = str(exc)

        power_w: float | None = None
        try:
            power_w = float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0
        except Exception as exc:
            reasons["power"] = str(exc)

        throttle_list: list[str] = []
        try:
            mask = int(nv.nvmlDeviceGetCurrentClocksEventReasons(h))
            throttle_map = [
                ("nvmlClocksEventReasonSwPowerCap", "sw_power_cap"),
                ("nvmlClocksEventReasonHwThermalSlowdown", "hw_thermal_slowdown"),
                ("nvmlClocksEventReasonSwThermalSlowdown", "sw_thermal_slowdown"),
                ("nvmlClocksEventReasonHwPowerBrakeSlowdown", "hw_power_brake_slowdown"),
            ]
            for attr, label in throttle_map:
                flag = getattr(nv, attr, 0)
                if flag and (mask & flag):
                    throttle_list.append(label)
        except Exception as exc:
            reasons["throttle"] = str(exc)

        return (
            GpuDeviceSample(
                util_pct=util_gpu,
                mem_activity_pct=util_mem,
                vram_used_mb=v_used,
                vram_total_mb=v_total,
                vram_free_mb=v_free,
                temp_c=temp_c,
                graphics_clock_mhz=gfx_clk,
                power_w=power_w,
                throttle_reasons=throttle_list,
            ),
            reasons,
        )

    def shutdown(self) -> None:
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._pynvml = None
            self._handle = None


def integrate_power_trapezoidal_j(samples: list[tuple[float, float]]) -> float | None:
    """Integrate timestamped (time_s, power_w) samples into Joules via trapezoidal rule."""
    if len(samples) < 2:
        return None
    total_j = 0.0
    for (t0, p0), (t1, p1) in itertools.pairwise(samples):
        dt = t1 - t0
        if dt > 0:
            total_j += 0.5 * (p0 + p1) * dt
    return total_j


def compute_gpu_energy(
    start_mj: int | None,
    end_mj: int | None,
    power_samples: list[tuple[float, float]],
    duration_s: float,
    idle_power_w: float | None = None,
    idle_baseline_valid: bool = False,
    idle_uncertainty_note: str | None = None,
    post_tail_cooldown_s: float = 0.0,
    tail_energy_j: float | None = None,
    scope: MonitoringScope = MonitoringScope.TASK,
    block_id: str | None = None,
) -> GpuEnergyMetrics:
    """Compute GPU energy preferring NVML cumulative counter with safe reset/fallback handling."""
    fallback_j = integrate_power_trapezoidal_j(power_samples)
    low_res = duration_s < 1.0

    def _build_adj(gross: float) -> tuple[float | None, bool, str | None]:
        if idle_power_w is None:
            return None, False, idle_uncertainty_note or "Idle baseline not measured"
        adj = gross - (idle_power_w * duration_s)
        if not idle_baseline_valid:
            return adj, False, idle_uncertainty_note or "Idle baseline did not stabilize"
        if adj < 0.0:
            return adj, False, "Negative baseline-adjusted energy (raw preserved, never clamped)"
        return adj, True, idle_uncertainty_note

    if start_mj is not None and end_mj is not None:
        if end_mj >= start_mj:
            gross_j = (end_mj - start_mj) / 1000.0
            adj_j, b_valid, b_note = _build_adj(gross_j)
            return GpuEnergyMetrics(
                scope=scope,
                method=EnergyMethod.NVML_CUMULATIVE_COUNTER,
                block_id=block_id,
                raw_energy_start_mj=start_mj,
                raw_energy_end_mj=end_mj,
                gross_gpu_energy_j=gross_j,
                idle_baseline_power_w=idle_power_w,
                baseline_adjusted_gpu_energy_j=adj_j,
                baseline_valid=b_valid,
                baseline_uncertainty_note=b_note,
                post_tail_cooldown_s=post_tail_cooldown_s,
                tail_energy_j=tail_energy_j,
                integration_fallback_energy_j=fallback_j,
                low_resolution_flag=low_res,
                counter_reset_detected=False,
            )
        if fallback_j is not None:
            adj_j, b_valid, b_note = _build_adj(fallback_j)
            return GpuEnergyMetrics(
                scope=scope,
                method=EnergyMethod.NVML_POWER_INTEGRATION,
                block_id=block_id,
                raw_energy_start_mj=start_mj,
                raw_energy_end_mj=end_mj,
                gross_gpu_energy_j=fallback_j,
                idle_baseline_power_w=idle_power_w,
                baseline_adjusted_gpu_energy_j=adj_j,
                baseline_valid=b_valid,
                baseline_uncertainty_note=b_note,
                post_tail_cooldown_s=post_tail_cooldown_s,
                tail_energy_j=tail_energy_j,
                integration_fallback_energy_j=fallback_j,
                low_resolution_flag=low_res,
                counter_reset_detected=True,
                unavailable_reason="NVML cumulative counter reset (end < start); fell back to power integration",
            )
        return GpuEnergyMetrics(
            scope=MonitoringScope.UNAVAILABLE,
            method=EnergyMethod.UNAVAILABLE,
            block_id=block_id,
            raw_energy_start_mj=start_mj,
            raw_energy_end_mj=end_mj,
            low_resolution_flag=low_res,
            counter_reset_detected=True,
            unavailable_reason="NVML cumulative counter reset and insufficient power samples",
        )

    if fallback_j is not None:
        adj_j, b_valid, b_note = _build_adj(fallback_j)
        return GpuEnergyMetrics(
            scope=scope,
            method=EnergyMethod.NVML_POWER_INTEGRATION,
            block_id=block_id,
            gross_gpu_energy_j=fallback_j,
            idle_baseline_power_w=idle_power_w,
            baseline_adjusted_gpu_energy_j=adj_j,
            baseline_valid=b_valid,
            baseline_uncertainty_note=b_note,
            post_tail_cooldown_s=post_tail_cooldown_s,
            tail_energy_j=tail_energy_j,
            integration_fallback_energy_j=fallback_j,
            low_resolution_flag=low_res,
        )

    return GpuEnergyMetrics(
        scope=MonitoringScope.UNAVAILABLE,
        method=EnergyMethod.UNAVAILABLE,
        block_id=block_id,
        low_resolution_flag=low_res,
        unavailable_reason="Neither cumulative energy counter nor power samples available",
    )


def check_disk_budget(path: Path, warn_gb: float = 8.0, abort_gb: float = 6.0) -> tuple[float, str]:
    """Return (free_gb, status) where status is 'ok', 'warn', or 'abort'."""
    usage = shutil.disk_usage(path.resolve())
    free_gb = float(usage.free) / 1e9
    if free_gb < abort_gb:
        return free_gb, "abort"
    if free_gb < warn_gb:
        return free_gb, "warn"
    return free_gb, "ok"


class ResourceMonitor:
    """Background resource monitor tracking CPU/RAM process trees and NVML GPU telemetry."""

    def __init__(
        self,
        sampling_interval_ms: int = 100,
        gpu_backend: GpuSensorBackend | None = None,
        enable_gpu: bool = True,
        process_scan_interval_s: float = 1.0,
    ) -> None:
        self.sampling_interval_ms = max(20, sampling_interval_ms)
        self.process_scan_interval_s = max(0.2, process_scan_interval_s)
        self._enable_gpu = enable_gpu
        self._gpu_backend = gpu_backend if gpu_backend is not None else (RealNvmlBackend() if enable_gpu else None)
        self._psutil = self._import_psutil()
        self._cached_procs: list[Any] = []
        self._last_scan_t: float = -1e9

    @staticmethod
    def _import_psutil() -> Any:
        try:
            import psutil

            return psutil
        except Exception:
            return None

    def _discover_tracked_processes(self, force_scan: bool = False) -> list[Any]:
        if self._psutil is None:
            return []
        now = time.perf_counter()
        if not force_scan and self._cached_procs and (now - self._last_scan_t) < self.process_scan_interval_s:
            return self._cached_procs

        tracked: list[Any] = []
        seen: set[tuple[int, float]] = set()
        try:
            self_proc = self._psutil.Process()
            key = (self_proc.pid, self_proc.create_time())
            seen.add(key)
            tracked.append(self_proc)
            for child in self_proc.children(recursive=True):
                ckey = (child.pid, child.create_time())
                if ckey not in seen:
                    seen.add(ckey)
                    tracked.append(child)
        except Exception:
            pass

        for proc in self._psutil.process_iter(["pid", "name", "create_time"]):
            try:
                pname = (proc.info.get("name") or "").lower()
                if "ollama" in pname:
                    pkey = (proc.info["pid"], float(proc.info["create_time"]))
                    if pkey not in seen:
                        seen.add(pkey)
                        tracked.append(proc)
            except Exception:
                continue
        self._cached_procs = tracked
        self._last_scan_t = now
        return tracked

    def measure_idle_gpu_power(self, duration_s: float = 2.0) -> float | None:
        """Sample idle GPU power over duration_s."""
        val, _valid, _note = self.measure_verified_idle_baseline(
            sample_s=duration_s,
            max_wait_s=max(duration_s, 0.5),
        )
        return val

    def measure_verified_idle_baseline(
        self,
        sample_s: float = 2.0,
        max_wait_s: float = 12.0,
        max_util_pct: float = 5.0,
        max_cv: float = 0.20,
    ) -> tuple[float | None, bool, str | None]:
        """Wait for sustained low GPU utilization & stable power, returning (power_w, valid, note)."""
        if self._gpu_backend is None:
            return None, False, "GPU backend disabled"
        avail, reason = self._gpu_backend.is_available()
        if not avail:
            return None, False, reason or "NVML unavailable"

        t_start = time.perf_counter()
        window_powers: list[float] = []
        window_utils: list[float] = []
        last_mean: float | None = None

        while True:
            window_powers.clear()
            window_utils.clear()
            w_end = time.perf_counter() + min(sample_s, 1.0)
            while time.perf_counter() < w_end:
                sample, _ = self._gpu_backend.sample_device()
                if sample.power_w is not None:
                    window_powers.append(sample.power_w)
                if sample.util_pct is not None:
                    window_utils.append(sample.util_pct)
                time.sleep(0.1)

            if window_powers:
                mean_p = sum(window_powers) / len(window_powers)
                sd_p = (
                    (sum((x - mean_p) ** 2 for x in window_powers) / len(window_powers)) ** 0.5
                    if len(window_powers) > 1
                    else 0.0
                )
                cv = (sd_p / mean_p) if mean_p > 0 else 0.0
                util_ok = (not window_utils) or (max(window_utils) <= max_util_pct)
                delta_ok = (last_mean is None) or (abs(mean_p - last_mean) / max(mean_p, 1.0) <= 0.10)
                if util_ok and cv <= max_cv and delta_ok and (time.perf_counter() - t_start) >= min(sample_s, 0.4):
                    return round(mean_p, 4), True, None
                last_mean = mean_p

            if (time.perf_counter() - t_start) >= max_wait_s:
                if window_powers:
                    mean_p = sum(window_powers) / len(window_powers)
                    return (
                        round(mean_p, 4),
                        False,
                        f"GPU idle baseline did not stabilize within {max_wait_s:.1f}s (util={window_utils[-1] if window_utils else None}%)",
                    )
                return None, False, "No GPU power samples collected during idle stabilization"

    def monitor_session(
        self,
        scope: MonitoringScope = MonitoringScope.TASK,
        block_id: str | None = None,
        idle_power_w: float | None = None,
        idle_baseline_valid: bool = False,
        idle_uncertainty_note: str | None = None,
        post_tail_cooldown_s: float = 0.0,
    ) -> _MonitorSession:
        """Create a context-managed sampling session."""
        return _MonitorSession(
            self,
            scope=scope,
            block_id=block_id,
            idle_power_w=idle_power_w,
            idle_baseline_valid=idle_baseline_valid,
            idle_uncertainty_note=idle_uncertainty_note,
            post_tail_cooldown_s=post_tail_cooldown_s,
        )

    def close(self) -> None:
        if self._gpu_backend is not None:
            self._gpu_backend.shutdown()


class _MonitorSession:
    """Context manager executing periodic CPU/RAM/GPU sampling on a background thread."""

    def __init__(
        self,
        monitor: ResourceMonitor,
        scope: MonitoringScope,
        block_id: str | None,
        idle_power_w: float | None,
        idle_baseline_valid: bool = False,
        idle_uncertainty_note: str | None = None,
        post_tail_cooldown_s: float = 0.0,
    ) -> None:
        self._m = monitor
        self._scope = scope
        self._block_id = block_id
        self._idle_power_w = idle_power_w
        self._idle_baseline_valid = idle_baseline_valid
        self._idle_uncertainty_note = idle_uncertainty_note
        self._post_tail_cooldown_s = post_tail_cooldown_s
        self._tail_energy_j: float | None = None
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._t0: float = 0.0
        self._t1: float = 0.0
        self._energy_start_mj: int | None = None
        self._energy_end_mj: int | None = None
        self._energy_err: str | None = None

        # Process CPU accounting keyed by (pid, create_time) -> [first_user, last_user, first_sys, last_sys]
        self._proc_cpu: dict[tuple[int, float], list[float]] = {}
        self._exited_lost = 0

        self._sys_cpu_samples: list[float] = []
        self._sys_ram_used_mb: list[float] = []
        self._sys_ram_avail_mb: list[float] = []
        self._proc_rss_mb: list[float] = []
        self._proc_uss_mb: list[float] = []
        self._swap_start_mb: float | None = None
        self._swap_end_mb: float | None = None
        self._ram_baseline_mb: float | None = None
        self._total_ram_mb: float | None = None

        self._gpu_samples: list[GpuDeviceSample] = []
        self._gpu_power_ts: list[tuple[float, float]] = []
        self._gpu_reasons: dict[str, str] = {}
        self._vram_baseline_mb: float | None = None
        self._sample_count = 0
        self._missed_samples = 0

    def __enter__(self) -> _MonitorSession:
        ps = self._m._psutil
        if ps is not None:
            try:
                ps.cpu_percent(interval=None)
                vm = ps.virtual_memory()
                self._total_ram_mb = float(vm.total) / (1024 * 1024)
                self._ram_baseline_mb = float(vm.total - vm.available) / (1024 * 1024)
                self._swap_start_mb = float(ps.swap_memory().used) / (1024 * 1024)
            except Exception:
                pass
            self._sample_processes(ps)

        if self._m._gpu_backend is not None:
            avail, reason = self._m._gpu_backend.is_available()
            if avail:
                self._energy_start_mj, self._energy_err = self._m._gpu_backend.read_cumulative_energy_mj()
                s0, _ = self._m._gpu_backend.sample_device()
                self._vram_baseline_mb = s0.vram_used_mb
            elif reason:
                self._gpu_reasons["nvml"] = reason

        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run_loop, name="apia-resource-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._t1 = time.perf_counter()

        ps = self._m._psutil
        if ps is not None:
            self._sample_processes(ps)
            try:
                self._swap_end_mb = float(ps.swap_memory().used) / (1024 * 1024)
            except Exception:
                pass

        if self._m._gpu_backend is not None:
            avail, _ = self._m._gpu_backend.is_available()
            if avail:
                if self._post_tail_cooldown_s > 0.0 and self._scope == MonitoringScope.BLOCK:
                    pre_tail_mj, err_pre = self._m._gpu_backend.read_cumulative_energy_mj()
                    time.sleep(self._post_tail_cooldown_s)
                    end_mj, err = self._m._gpu_backend.read_cumulative_energy_mj()
                    if end_mj is not None:
                        self._energy_end_mj = end_mj
                        if pre_tail_mj is not None and end_mj >= pre_tail_mj:
                            self._tail_energy_j = (end_mj - pre_tail_mj) / 1000.0
                    elif err and not self._energy_err:
                        self._energy_err = err
                    elif err_pre and not self._energy_err:
                        self._energy_err = err_pre
                else:
                    end_mj, err = self._m._gpu_backend.read_cumulative_energy_mj()
                    if end_mj is not None:
                        self._energy_end_mj = end_mj
                    elif err and not self._energy_err:
                        self._energy_err = err

    def _sample_processes(self, ps: Any) -> None:
        rss_sum = 0.0
        uss_sum = 0.0
        uss_supported = False
        for proc in self._m._discover_tracked_processes():
            try:
                key = (proc.pid, proc.create_time())
                ct = proc.cpu_times()
                u_t, s_t = float(ct.user), float(ct.system)
                if key not in self._proc_cpu:
                    self._proc_cpu[key] = [u_t, u_t, s_t, s_t]
                else:
                    self._proc_cpu[key][1] = max(self._proc_cpu[key][1], u_t)
                    self._proc_cpu[key][3] = max(self._proc_cpu[key][3], s_t)

                try:
                    mfi = proc.memory_full_info()
                    rss_sum += float(mfi.rss) / (1024 * 1024)
                    uss_sum += float(mfi.uss) / (1024 * 1024)
                    uss_supported = True
                except Exception:
                    mi = proc.memory_info()
                    rss_sum += float(mi.rss) / (1024 * 1024)
            except (ps.NoSuchProcess, ps.AccessDenied):
                self._exited_lost += 1
            except Exception:
                continue

        if rss_sum > 0:
            self._proc_rss_mb.append(rss_sum)
        if uss_supported and uss_sum > 0:
            self._proc_uss_mb.append(uss_sum)

    def _run_loop(self) -> None:
        interval_s = self._m.sampling_interval_ms / 1000.0
        next_tick = time.perf_counter()
        ps = self._m._psutil

        while not self._stop_evt.is_set():
            now = time.perf_counter()
            if now - next_tick > interval_s * 1.5:
                self._missed_samples += 1

            self._sample_count += 1
            if ps is not None:
                try:
                    self._sys_cpu_samples.append(float(ps.cpu_percent(interval=None)))
                    vm = ps.virtual_memory()
                    self._sys_ram_used_mb.append(float(vm.total - vm.available) / (1024 * 1024))
                    self._sys_ram_avail_mb.append(float(vm.available) / (1024 * 1024))
                except Exception:
                    pass
                self._sample_processes(ps)

            if self._m._gpu_backend is not None:
                avail, _ = self._m._gpu_backend.is_available()
                if avail:
                    gs, greasons = self._m._gpu_backend.sample_device()
                    self._gpu_reasons.update(greasons)
                    self._gpu_samples.append(gs)
                    if gs.power_w is not None:
                        self._gpu_power_ts.append((time.perf_counter(), gs.power_w))

            next_tick += interval_s
            wait_s = next_tick - time.perf_counter()
            if wait_s > 0:
                self._stop_evt.wait(wait_s)
            else:
                next_tick = time.perf_counter()

    def build_measurement(self) -> ResourceMeasurement:
        dur_s = max(1e-6, self._t1 - self._t0)
        ps = self._m._psutil
        logical_cores = ps.cpu_count(logical=True) if ps is not None else None

        user_s = sum(v[1] - v[0] for v in self._proc_cpu.values()) if self._proc_cpu else None
        kern_s = sum(v[3] - v[2] for v in self._proc_cpu.values()) if self._proc_cpu else None
        tot_cpu_s = (user_s + kern_s) if (user_s is not None and kern_s is not None) else None
        cpu_pct_1core = (tot_cpu_s / dur_s * 100.0) if tot_cpu_s is not None else None

        cpu_reasons: dict[str, str] = {}
        if ps is None:
            cpu_reasons["psutil"] = "psutil package not installed"
        cpu_reasons["cpu_energy_j"] = "Hardware CPU energy counters unavailable on Windows without kernel driver"

        cpu = CpuMetrics(
            scope=MonitoringScope.TASK if ps is not None else MonitoringScope.UNAVAILABLE,
            logical_cores=logical_cores,
            system_cpu_pct_avg=(
                sum(self._sys_cpu_samples) / len(self._sys_cpu_samples) if self._sys_cpu_samples else None
            ),
            system_cpu_pct_peak_sampled=max(self._sys_cpu_samples) if self._sys_cpu_samples else None,
            tracked_user_time_s=user_s,
            tracked_kernel_time_s=kern_s,
            tracked_total_cpu_time_s=tot_cpu_s,
            tracked_cpu_pct_avg_1core=cpu_pct_1core,
            exited_child_processes_lost=self._exited_lost,
            unavailable_reasons=cpu_reasons,
        )

        ram_peak = max(self._sys_ram_used_mb) if self._sys_ram_used_mb else None
        inc_ram = (
            ram_peak - self._ram_baseline_mb
            if (ram_peak is not None and self._ram_baseline_mb is not None)
            else None
        )
        swap_delta = (
            self._swap_end_mb - self._swap_start_mb
            if (self._swap_end_mb is not None and self._swap_start_mb is not None)
            else None
        )
        ram = RamMetrics(
            total_physical_mb=self._total_ram_mb,
            available_min_mb=min(self._sys_ram_avail_mb) if self._sys_ram_avail_mb else None,
            system_used_baseline_mb=self._ram_baseline_mb,
            system_used_avg_mb=(
                sum(self._sys_ram_used_mb) / len(self._sys_ram_used_mb) if self._sys_ram_used_mb else None
            ),
            system_used_peak_sampled_mb=ram_peak,
            tracked_rss_peak_sampled_mb=max(self._proc_rss_mb) if self._proc_rss_mb else None,
            tracked_uss_peak_sampled_mb=max(self._proc_uss_mb) if self._proc_uss_mb else None,
            incremental_system_ram_peak_mb=inc_ram,
            swap_used_delta_mb=swap_delta,
            unavailable_reasons={"psutil": "psutil unavailable"} if ps is None else {},
        )

        dev_name, drv_ver = (
            self._m._gpu_backend.device_info() if self._m._gpu_backend is not None else (None, None)
        )
        utils = [g.util_pct for g in self._gpu_samples if g.util_pct is not None]
        mem_acts = [g.mem_activity_pct for g in self._gpu_samples if g.mem_activity_pct is not None]
        temps = [g.temp_c for g in self._gpu_samples if g.temp_c is not None]
        clks = [g.graphics_clock_mhz for g in self._gpu_samples if g.graphics_clock_mhz is not None]
        pwrs = [g.power_w for g in self._gpu_samples if g.power_w is not None]
        throttles = sorted({t for g in self._gpu_samples if g.throttle_reasons for t in g.throttle_reasons})
        gpu_reasons = dict(self._gpu_reasons)
        gpu_reasons.setdefault("per_process_vram", "Unsupported under Windows WDDM driver model")

        gpu = GpuMetrics(
            device_name=dev_name,
            driver_version=drv_ver,
            gpu_util_pct_avg=sum(utils) / len(utils) if utils else None,
            gpu_util_pct_peak_sampled=max(utils) if utils else None,
            mem_activity_pct_avg=sum(mem_acts) / len(mem_acts) if mem_acts else None,
            temp_c_avg=sum(temps) / len(temps) if temps else None,
            temp_c_peak_sampled=max(temps) if temps else None,
            graphics_clock_mhz_avg=sum(clks) / len(clks) if clks else None,
            power_w_avg=sum(pwrs) / len(pwrs) if pwrs else None,
            power_w_peak_sampled=max(pwrs) if pwrs else None,
            throttle_events_observed=throttles,
            unavailable_reasons=gpu_reasons,
        )

        v_used = [g.vram_used_mb for g in self._gpu_samples if g.vram_used_mb is not None]
        v_tot = [g.vram_total_mb for g in self._gpu_samples if g.vram_total_mb is not None]
        v_free = [g.vram_free_mb for g in self._gpu_samples if g.vram_free_mb is not None]
        vram = VramMetrics(
            total_vram_mb=v_tot[0] if v_tot else None,
            baseline_vram_used_mb=self._vram_baseline_mb,
            avg_vram_used_mb=sum(v_used) / len(v_used) if v_used else None,
            peak_sampled_vram_used_mb=max(v_used) if v_used else None,
            available_min_vram_mb=min(v_free) if v_free else None,
            unavailable_reasons={"per_process_vram": "Unsupported under WDDM"},
        )

        energy = compute_gpu_energy(
            start_mj=self._energy_start_mj,
            end_mj=self._energy_end_mj,
            power_samples=self._gpu_power_ts,
            duration_s=dur_s,
            idle_power_w=self._idle_power_w,
            idle_baseline_valid=self._idle_baseline_valid,
            idle_uncertainty_note=self._idle_uncertainty_note,
            post_tail_cooldown_s=self._post_tail_cooldown_s,
            tail_energy_j=self._tail_energy_j,
            scope=self._scope,
            block_id=self._block_id,
        )
        if self._energy_err and not energy.unavailable_reason:
            energy = energy.model_copy(update={"unavailable_reason": self._energy_err})

        return ResourceMeasurement(
            requested_interval_ms=self._m.sampling_interval_ms,
            actual_sample_count=self._sample_count,
            actual_sampling_hz=(self._sample_count / dur_s) if self._sample_count > 0 else 0.0,
            missed_samples=self._missed_samples,
            duration_s=dur_s,
            cpu=cpu,
            ram=ram,
            gpu=gpu,
            vram=vram,
            energy=energy,
            storage=StorageMetrics(),
        )


def detect_monitoring_capabilities() -> dict[str, Any]:
    """Non-invasive capability probe of psutil, NVML, energy counters, and disk space."""
    ps_ok = False
    logical_cores = None
    ram_mb = None
    try:
        import psutil

        ps_ok = True
        logical_cores = psutil.cpu_count(logical=True)
        ram_mb = round(psutil.virtual_memory().total / (1024 * 1024), 1)
    except Exception:
        pass

    backend = RealNvmlBackend()
    nvml_ok, nvml_err = backend.is_available()
    dev_name, drv = backend.device_info() if nvml_ok else (None, None)
    energy_mj, energy_err = backend.read_cumulative_energy_mj() if nvml_ok else (None, nvml_err)
    sample, sample_reasons = backend.sample_device() if nvml_ok else (GpuDeviceSample(), {})
    backend.shutdown()

    free_gb, disk_status = check_disk_budget(Path("."))
    return {
        "psutil_available": ps_ok,
        "logical_cores": logical_cores,
        "total_ram_mb": ram_mb,
        "nvml_available": nvml_ok,
        "nvml_error": nvml_err,
        "gpu_name": dev_name,
        "driver_version": drv,
        "cumulative_energy_supported": energy_mj is not None,
        "cumulative_energy_mj_sample": energy_mj,
        "cumulative_energy_error": energy_err,
        "gpu_power_w_sample": sample.power_w,
        "vram_total_mb": sample.vram_total_mb,
        "per_process_vram_supported": False,
        "cpu_energy_supported": False,
        "sensor_unavailable_reasons": sample_reasons,
        "disk_free_gb": round(free_gb, 2),
        "disk_status": disk_status,
    }


def capture_environmental_snapshot(
    provider: Any | None = None,
    disk_path: Path | None = None,
    min_avail_ram_mb: float = 512.0,
    max_bg_cpu_pct: float = 50.0,
    max_gpu_temp_c: float = 82.0,
) -> dict[str, Any]:
    """Capture host RAM, CPU, GPU thermal/power/VRAM, disk, and resident-model state per block."""
    import psutil

    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    avail_ram_mb = round(float(vm.available) / (1024 * 1024), 2)
    swap_used_mb = round(float(sw.used) / (1024 * 1024), 2)
    bg_cpu_pct = round(float(psutil.cpu_percent(interval=0.1)), 2)
    free_gb, disk_state = check_disk_budget(disk_path or Path("."))

    gpu_util = gpu_temp = gpu_power = vram_avail = vram_used = None
    backend = RealNvmlBackend()
    ok, _ = backend.is_available()
    if ok:
        sample, _ = backend.sample_device()
        gpu_util = sample.util_pct
        gpu_temp = sample.temp_c
        gpu_power = sample.power_w
        vram_avail = sample.vram_free_mb
        vram_used = sample.vram_used_mb
    backend.shutdown()

    resident_models: list[dict[str, Any]] = []
    if provider is not None:
        try:
            for r in provider.get_residency():
                resident_models.append(
                    {
                        "name": r.name,
                        "digest": r.digest,
                        "size_vram_mb": round(r.size_vram_bytes / (1024 * 1024), 2) if r.size_vram_bytes is not None else None,
                    }
                )
        except Exception:
            pass

    pressure_flags: list[str] = []
    if avail_ram_mb < min_avail_ram_mb:
        pressure_flags.append(f"low_avail_ram_mb({avail_ram_mb:.1f}<{min_avail_ram_mb})")
    if bg_cpu_pct > max_bg_cpu_pct:
        pressure_flags.append(f"high_bg_cpu_pct({bg_cpu_pct:.1f}>{max_bg_cpu_pct})")
    if gpu_temp is not None and gpu_temp > max_gpu_temp_c:
        pressure_flags.append(f"high_gpu_temp_c({gpu_temp:.1f}>{max_gpu_temp_c})")
    if disk_state != "ok":
        pressure_flags.append(f"disk_{disk_state}({free_gb:.2f}GB)")

    return {
        "avail_ram_mb": avail_ram_mb,
        "swap_used_mb": swap_used_mb,
        "bg_cpu_pct": bg_cpu_pct,
        "gpu_util_pct": gpu_util,
        "gpu_temp_c": gpu_temp,
        "gpu_power_w": gpu_power,
        "vram_used_mb": vram_used,
        "vram_avail_mb": vram_avail,
        "resident_models": resident_models,
        "disk_free_gb": round(free_gb, 3),
        "pressure_flags": pressure_flags,
        "ready": len(pressure_flags) == 0,
    }
