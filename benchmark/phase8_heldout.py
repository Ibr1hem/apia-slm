"""Phase 8 final held-out benchmark generator (Tier 600: 48 acquisition + 600 evaluation tasks, seed 20261129)."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from benchmark.oracle import compute_reference_output
from benchmark.schema import BenchmarkTask, OracleSpec
from benchmark.validator import validate_benchmark_integrity

HELDOUT_SEED = 20261129


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _mk_task(
    *,
    task_id: str,
    partition: str,
    domain: str,
    task_family: str,
    template_id: str,
    complexity: str,
    task_category: str,
    instruction: str,
    fixture_relpath: str,
    fixtures_dir: Path,
    operation: str,
    params: dict[str, Any],
    expected_action: str = "execute",
    expected_output_shape: str = "mapping",
    alts: list[dict[str, Any]] | None = None,
) -> BenchmarkTask:
    fpath = (fixtures_dir / fixture_relpath).resolve()
    expected_output = (
        compute_reference_output(fpath, operation, params) if expected_action == "execute" else None
    )
    return BenchmarkTask(
        task_id=task_id,
        partition=partition,  # type: ignore[arg-type]
        domain=domain,  # type: ignore[arg-type]
        task_family=task_family,
        template_id=template_id,
        complexity=complexity,  # type: ignore[arg-type]
        task_category=task_category,  # type: ignore[arg-type]
        instruction=instruction,
        fixture_relpath=fixture_relpath,
        oracle=OracleSpec(
            operation=operation,
            params=params,
            expected_action=expected_action,  # type: ignore[arg-type]
            expected_output=expected_output,
            expected_output_shape=expected_output_shape,  # type: ignore[arg-type]
            discriminative_alternatives=alts or [],
        ),
    )


def _materialize_heldout_fixtures(fix_dir: Path, rng: random.Random) -> None:
    fix_dir.mkdir(parents=True, exist_ok=True)

    # --- Disjoint Acquisition Fixtures (p8_acq_*) ---
    _write_csv(
        fix_dir / "p8_acq_ledger.csv",
        ["tx_id", "branch", "tier", "state", "units", "amount_usd"],
        [
            {"tx_id": f"TX{i}", "branch": ["east", "west", "south"][i % 3], "tier": ["gold", "silver"][i % 2], "state": "settled" if i % 4 != 0 else "void", "units": str(2 + (i * 3) % 19), "amount_usd": str(round(45.0 + rng.uniform(10.0, 420.0), 1))}
            for i in range(1, 10)
        ],
    )
    _write_csv(
        fix_dir / "p8_acq_nodes.csv",
        ["node_id", "rack_grp", "mode", "ping_ms", "load_pct"],
        [
            {"node_id": f"N{i}", "rack_grp": ["core", "edge", "gpu"][i % 3], "mode": "online" if i % 3 != 0 else "standby", "ping_ms": str(round(5.0 + i * 7.3 + rng.uniform(0.1, 3.0), 1)), "load_pct": str(round(12.0 + i * 6.5, 1))}
            for i in range(1, 9)
        ],
    )
    (fix_dir / "p8_acq_jobs.json").write_text(
        json.dumps(
            {
                "cluster": {"name": "acq-cluster-a", "ver": "8.1.0"},
                "limits": {"max_retries": 3},
                "pipeline": {
                    "runs": [
                        {"id": f"R{i}", "pool": ["nvme", "ssd", "gpu"][i % 3], "status": "ok" if i % 4 != 0 else "err", "dur_s": round(11.0 + i * 8.4, 1), "ram_gb": 8 * (1 + (i % 4))}
                        for i in range(1, 8)
                    ]
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (fix_dir / "p8_acq_syslog.txt").write_text(
        "INFO: boot ok\nWARN: queue high\nwarn: cache miss\nERROR: socket timeout\nALERT: disk 90%\nINFO: health pass\n",
        encoding="utf-8",
    )
    (fix_dir / "p8_acq_settings.md").write_text(
        "env: acq-sandbox\nengine: v8\nreplicas: 4\nregion: eu-central\n",
        encoding="utf-8",
    )

    # --- Disjoint Held-Out Evaluation Fixtures (p8_eval_*) ---
    # 1. Renamed same-schema CSVs for Cat A filename-equivalence recurrence (distinct rows/hashes!)
    _write_csv(
        fix_dir / "p8_eval_ledger_mirror.csv",
        ["tx_id", "branch", "tier", "state", "units", "amount_usd"],
        [
            {"tx_id": f"M{i}", "branch": ["east", "west", "south"][i % 3], "tier": ["gold", "silver"][i % 2], "state": "settled" if i % 3 != 0 else "void", "units": str(4 + (i * 5) % 23), "amount_usd": str(round(80.0 + rng.uniform(15.0, 510.0), 1))}
            for i in range(1, 11)
        ],
    )
    _write_csv(
        fix_dir / "p8_eval_nodes_mirror.csv",
        ["node_id", "rack_grp", "mode", "ping_ms", "load_pct"],
        [
            {"node_id": f"NM{i}", "rack_grp": ["core", "edge", "gpu"][i % 3], "mode": "online" if i % 4 != 0 else "standby", "ping_ms": str(round(8.0 + i * 9.1 + rng.uniform(0.2, 4.0), 1)), "load_pct": str(round(18.0 + i * 5.7, 1))}
            for i in range(1, 10)
        ],
    )
    # 2. Distinct-schema CSVs
    _write_csv(
        fix_dir / "p8_eval_cargo.csv",
        ["crate", "port", "vessel", "status", "mass_kg", "tariff_eur"],
        [
            {"crate": f"C{i}", "port": ["oslo", "hamburg", "rotterdam", "gdansk"][i % 4], "vessel": ["sea", "rail", "air"][i % 3], "status": "cleared" if i % 4 != 0 else "held", "mass_kg": str(10 + i * 7), "tariff_eur": str(round(65.0 + i * 28.5, 1))}
            for i in range(1, 13)
        ],
    )
    _write_csv(
        fix_dir / "p8_eval_climate.csv",
        ["station", "sector", "phase", "temp_c", "humidity_pct"],
        [
            {"station": f"ST{i}", "sector": ["alpine", "coastal", "basin"][i % 3], "phase": "active" if i % 3 != 0 else "idle", "temp_c": str(round(-8.5 + i * 5.4, 1)), "humidity_pct": str(round(32.0 + i * 4.8, 1))}
            for i in range(1, 11)
        ],
    )
    _write_csv(
        fix_dir / "p8_eval_compute.csv",
        ["host", "zone", "health", "latency_ms", "power_w"],
        [
            {"host": f"H{i}", "zone": ["az1", "az2", "az3"][i % 3], "health": "ok" if i % 4 != 0 else "degraded", "latency_ms": str(round(6.0 + i * 11.2, 1)), "power_w": str(round(115.0 + i * 37.5, 1))}
            for i in range(1, 11)
        ],
    )
    _write_csv(
        fix_dir / "p8_eval_invoices.csv",
        ["inv_id", "dept", "state", "seats", "total_usd"],
        [
            {"inv_id": f"INV{i}", "dept": ["cloud", "sec", "ml", "ops"][i % 4], "state": "paid" if i % 5 != 0 else "disputed", "seats": str(5 + i * 4), "total_usd": str(round(180.0 + i * 95.0, 1))}
            for i in range(1, 11)
        ],
    )
    # 3. Distinct JSONs
    (fix_dir / "p8_eval_jobs_mirror.json").write_text(
        json.dumps(
            {
                "cluster": {"name": "eval-cluster-m", "ver": "9.4.2"},
                "limits": {"max_retries": 6},
                "pipeline": {
                    "runs": [
                        {"id": f"RM{i}", "pool": ["nvme", "ssd", "gpu"][i % 3], "status": "ok" if i % 3 != 0 else "err", "dur_s": round(14.0 + i * 9.3, 1), "ram_gb": 16 * (1 + (i % 3))}
                        for i in range(1, 9)
                    ]
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (fix_dir / "p8_eval_telemetry.json").write_text(
        json.dumps(
            {
                "service": {"owner": "core-sre", "release": "10.2.1"},
                "quota": {"max_workers": 24},
                "envelope": {
                    "tasks": [
                        {"tid": f"TK{i}", "tier": ["fast", "batch", "archive"][i % 3], "state": "done" if i % 4 != 0 else "failed", "elapsed_s": round(9.5 + i * 12.1, 1), "mem_mb": 512 * (1 + (i % 4))}
                        for i in range(1, 10)
                    ]
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # 4. Distinct text/log/md fixtures
    (fix_dir / "p8_eval_syslog_mirror.txt").write_text(
        "INFO: mirror start\nWARN: mirror skew\nwarn: mirror retry\nERROR: mirror timeout\nALERT: mirror full\nINFO: mirror ok\nWARN: mirror lag\n",
        encoding="utf-8",
    )
    (fix_dir / "p8_eval_daemon.log").write_text(
        "STATUS=OK svc=auth\nFAIL: conn reset\nfail: warm miss\nERROR: quota full\nSTATUS=DEGRADED svc=queue\nSTATUS=OK svc=billing\nDEBUG: heartbeat\nFAIL: timeout\n",
        encoding="utf-8",
    )
    (fix_dir / "p8_eval_profile.md").write_text(
        "cluster_tag: heldout-eu-01\nbackend: nvme\nscheduler: apia\nworkers: 32\n",
        encoding="utf-8",
    )


def create_phase8_heldout_benchmark(
    root_dir: Path,
    seed: int = HELDOUT_SEED,
) -> tuple[Path, Path, list[BenchmarkTask], list[BenchmarkTask], dict[str, Any]]:
    """Materialize Tier 600 held-out benchmark (48 acquisition + 600 evaluation tasks)."""
    rng = random.Random(seed)
    root_dir = root_dir.resolve()
    fix_dir = root_dir / "fixtures"
    _materialize_heldout_fixtures(fix_dir, rng)

    # -----------------------------------------------------------------------
    # 1. 48 Acquisition Tasks (p8_acq_*)
    # -----------------------------------------------------------------------
    acq_specs: list[tuple[str, str, str, str, str, str, str, dict[str, Any], str]] = [
        ("acq_01", "numerical", "csv_aggregate", "acq_csv_sum", "single_step", "Compute the sum of amount_usd in p8_acq_ledger.csv.", "p8_acq_ledger.csv", "csv_aggregate", {"value_col": "amount_usd", "metric": "sum"}, "mapping"),
        ("acq_02", "numerical", "csv_aggregate", "acq_csv_mean", "single_step", "Calculate the mean of units in p8_acq_ledger.csv.", "p8_acq_ledger.csv", "csv_aggregate", {"value_col": "units", "metric": "mean"}, "mapping"),
        ("acq_03", "numerical", "csv_aggregate", "acq_csv_median", "single_step", "Find the median of ping_ms in p8_acq_nodes.csv.", "p8_acq_nodes.csv", "csv_aggregate", {"value_col": "ping_ms", "metric": "median"}, "mapping"),
        ("acq_04", "numerical", "csv_aggregate", "acq_csv_min", "single_step", "Compute the min of load_pct in p8_acq_nodes.csv.", "p8_acq_nodes.csv", "csv_aggregate", {"value_col": "load_pct", "metric": "min"}, "mapping"),
        ("acq_05", "numerical", "csv_aggregate", "acq_csv_max", "single_step", "Compute the max of amount_usd in p8_acq_ledger.csv.", "p8_acq_ledger.csv", "csv_aggregate", {"value_col": "amount_usd", "metric": "max"}, "mapping"),
        ("acq_06", "numerical", "csv_aggregate", "acq_csv_std", "single_step", "Compute the standard deviation of ping_ms in p8_acq_nodes.csv.", "p8_acq_nodes.csv", "csv_aggregate", {"value_col": "ping_ms", "metric": "std"}, "mapping"),
        ("acq_07", "numerical", "csv_aggregate", "acq_csv_cnt", "single_step", "Count numeric records of units in p8_acq_ledger.csv.", "p8_acq_ledger.csv", "csv_aggregate", {"value_col": "units", "metric": "count"}, "mapping"),
        ("acq_08", "numerical", "csv_filter_aggregate", "acq_csv_fagg_sum", "multi_step", "Filter p8_acq_ledger.csv where state equals settled and compute the sum of amount_usd.", "p8_acq_ledger.csv", "csv_aggregate", {"filter_field": "state", "filter_value": "settled", "value_col": "amount_usd", "metric": "sum"}, "mapping"),
        ("acq_09", "numerical", "csv_filter_aggregate", "acq_csv_fagg_mean", "multi_step", "Filter p8_acq_nodes.csv where mode equals online and calculate the mean of ping_ms.", "p8_acq_nodes.csv", "csv_aggregate", {"filter_field": "mode", "filter_value": "online", "value_col": "ping_ms", "metric": "mean"}, "mapping"),
        ("acq_10", "numerical", "csv_filter_aggregate", "acq_csv_fagg_max", "multi_step", "Filter p8_acq_ledger.csv where tier equals gold and compute the max of units.", "p8_acq_ledger.csv", "csv_aggregate", {"filter_field": "tier", "filter_value": "gold", "value_col": "units", "metric": "max"}, "mapping"),
        ("acq_11", "numerical", "csv_filter_aggregate", "acq_csv_fagg_gt", "multi_step", "Filter p8_acq_nodes.csv where ping_ms > 25 and compute the sum of load_pct.", "p8_acq_nodes.csv", "csv_aggregate", {"filter_field": "ping_ms", "filter_op": "gt", "filter_value": "25", "value_col": "load_pct", "metric": "sum"}, "mapping"),
        ("acq_12", "numerical", "csv_filter_aggregate", "acq_csv_fagg_neq", "multi_step", "Exclude rows where state equals void in p8_acq_ledger.csv and compute the sum of amount_usd.", "p8_acq_ledger.csv", "csv_aggregate", {"filter_field": "state", "filter_op": "neq", "filter_value": "void", "value_col": "amount_usd", "metric": "sum"}, "mapping"),
        ("acq_13", "tabular", "csv_group_mapping", "acq_csv_grp_sum", "multi_step", "Compute the sum of amount_usd grouped by branch in p8_acq_ledger.csv as a mapping.", "p8_acq_ledger.csv", "csv_filter_group_mapping", {"group_col": "branch", "value_col": "amount_usd", "metric": "sum"}, "mapping"),
        ("acq_14", "tabular", "csv_group_mapping", "acq_csv_grp_mean", "multi_step", "Calculate the mean of load_pct grouped by rack_grp in p8_acq_nodes.csv as a mapping.", "p8_acq_nodes.csv", "csv_filter_group_mapping", {"group_col": "rack_grp", "value_col": "load_pct", "metric": "mean"}, "mapping"),
        ("acq_15", "tabular", "csv_filter_group_mapping", "acq_csv_fgrp_sum", "multi_step", "Filter p8_acq_ledger.csv where state equals settled, then compute the sum of units grouped by branch as a mapping.", "p8_acq_ledger.csv", "csv_filter_group_mapping", {"filter_field": "state", "filter_value": "settled", "group_col": "branch", "value_col": "units", "metric": "sum"}, "mapping"),
        ("acq_16", "tabular", "csv_filter_group_mapping", "acq_csv_fgrp_mean", "multi_step", "Filter p8_acq_nodes.csv where mode equals online, then calculate the mean of ping_ms grouped by rack_grp as a mapping.", "p8_acq_nodes.csv", "csv_filter_group_mapping", {"filter_field": "mode", "filter_value": "online", "group_col": "rack_grp", "value_col": "ping_ms", "metric": "mean"}, "mapping"),
        ("acq_17", "tabular", "csv_sort_first", "acq_csv_sort_asc", "multi_step", "Sort rows in p8_acq_nodes.csv ascending by ping_ms and return the first record.", "p8_acq_nodes.csv", "csv_sort_first", {"by": "ping_ms", "descending": False, "numeric": True}, "record"),
        ("acq_18", "tabular", "csv_sort_first", "acq_csv_sort_desc", "multi_step", "Sort rows in p8_acq_ledger.csv descending by amount_usd and return the first record.", "p8_acq_ledger.csv", "csv_sort_first", {"by": "amount_usd", "descending": True, "numeric": True}, "record"),
        ("acq_19", "tabular", "csv_filter_sort_first", "acq_csv_fsort_desc", "multi_step", "Filter p8_acq_ledger.csv where state equals settled, sort descending by amount_usd, and return the first record.", "p8_acq_ledger.csv", "csv_sort_first", {"filter_field": "state", "filter_value": "settled", "by": "amount_usd", "descending": True, "numeric": True}, "record"),
        ("acq_20", "tabular", "csv_filter_sort_first", "acq_csv_fsort_asc", "multi_step", "Filter p8_acq_nodes.csv where mode equals online, sort ascending by ping_ms, and return the first record.", "p8_acq_nodes.csv", "csv_sort_first", {"filter_field": "mode", "filter_value": "online", "by": "ping_ms", "descending": False, "numeric": True}, "record"),
        ("acq_21", "tabular", "csv_sort_top_k", "acq_csv_topk_desc", "multi_step", "Sort rows in p8_acq_nodes.csv descending by load_pct and return top 2 records.", "p8_acq_nodes.csv", "csv_sort_top_k", {"by": "load_pct", "descending": True, "numeric": True, "k": 2}, "rows"),
        ("acq_22", "tabular", "csv_sort_top_k", "acq_csv_topk_asc", "multi_step", "Sort rows in p8_acq_nodes.csv ascending by ping_ms and return top 3 records.", "p8_acq_nodes.csv", "csv_sort_top_k", {"by": "ping_ms", "descending": False, "numeric": True, "k": 3}, "rows"),
        ("acq_23", "tabular", "csv_filter_sort_top_k", "acq_csv_ftopk", "multi_step", "Filter p8_acq_ledger.csv where state equals settled, sort descending by units, and return top 2 records.", "p8_acq_ledger.csv", "csv_sort_top_k", {"filter_field": "state", "filter_value": "settled", "by": "units", "descending": True, "numeric": True, "k": 2}, "rows"),
        ("acq_24", "numerical", "csv_normalize_first", "acq_csv_norm_mm", "multi_step", "Normalize ping_ms using minmax in p8_acq_nodes.csv and return the first record.", "p8_acq_nodes.csv", "csv_normalize_first", {"field": "ping_ms", "method": "minmax"}, "record"),
        ("acq_25", "numerical", "csv_normalize_first", "acq_csv_norm_z", "multi_step", "Normalize load_pct using zscore in p8_acq_nodes.csv and return the first record.", "p8_acq_nodes.csv", "csv_normalize_first", {"field": "load_pct", "method": "zscore"}, "record"),
        ("acq_26", "multistep", "csv_filter_normalize_first", "acq_csv_fnorm_mm", "multi_step", "Filter p8_acq_nodes.csv where mode equals online, normalize ping_ms with minmax, and return the first record.", "p8_acq_nodes.csv", "csv_normalize_first", {"filter_field": "mode", "filter_value": "online", "field": "ping_ms", "method": "minmax"}, "record"),
        ("acq_27", "multistep", "csv_group_sort_first", "acq_csv_gsort_desc", "multi_step", "Group p8_acq_ledger.csv by branch, compute sum of amount_usd, sort descending by sum, and return the first record.", "p8_acq_ledger.csv", "csv_group_sort_first", {"group_col": "branch", "value_col": "amount_usd", "metric": "sum", "descending": True}, "record"),
        ("acq_28", "multistep", "csv_group_sort_first", "acq_csv_gsort_asc", "multi_step", "Group p8_acq_nodes.csv by rack_grp, compute sum of load_pct, sort ascending by sum, and return the first record.", "p8_acq_nodes.csv", "csv_group_sort_first", {"group_col": "rack_grp", "value_col": "load_pct", "metric": "sum", "descending": False}, "record"),
        ("acq_29", "multistep", "csv_filter_group_sort_first", "acq_csv_fgsort_asc", "multi_step", "Filter p8_acq_ledger.csv where state equals settled, group by branch, compute sum of units, sort ascending by sum, and return the first record.", "p8_acq_ledger.csv", "csv_group_sort_first", {"filter_field": "state", "filter_value": "settled", "group_col": "branch", "value_col": "units", "metric": "sum", "descending": False}, "record"),
        ("acq_30", "multistep", "csv_filter_group_sort_first", "acq_csv_fgsort_desc", "multi_step", "Filter p8_acq_nodes.csv where mode equals online, group by rack_grp, compute sum of load_pct, sort descending by sum, and return the first record.", "p8_acq_nodes.csv", "csv_group_sort_first", {"filter_field": "mode", "filter_value": "online", "group_col": "rack_grp", "value_col": "load_pct", "metric": "sum", "descending": True}, "record"),
        ("acq_31", "json", "json_extract_path", "acq_json_path1", "single_step", "Extract cluster.ver from p8_acq_jobs.json.", "p8_acq_jobs.json", "json_extract_scalar", {"path": "cluster.ver"}, "scalar"),
        ("acq_32", "json", "json_extract_path", "acq_json_path2", "single_step", "Extract limits.max_retries from p8_acq_jobs.json.", "p8_acq_jobs.json", "json_extract_scalar", {"path": "limits.max_retries"}, "scalar"),
        ("acq_33", "json", "json_extract_mapping", "acq_json_map", "single_step", "Extract the full mapping object at cluster from p8_acq_jobs.json.", "p8_acq_jobs.json", "json_extract_mapping", {"path": "cluster"}, "mapping"),
        ("acq_34", "json", "json_rows_aggregate", "acq_json_agg1", "multi_step", "From p8_acq_jobs.json extract rows from pipeline.runs and compute the sum of dur_s.", "p8_acq_jobs.json", "json_path_aggregate", {"key_path": "pipeline.runs", "value_col": "dur_s", "metric": "sum"}, "mapping"),
        ("acq_35", "json", "json_rows_aggregate", "acq_json_agg2", "multi_step", "From p8_acq_jobs.json extract rows from pipeline.runs and compute the mean of ram_gb.", "p8_acq_jobs.json", "json_path_aggregate", {"key_path": "pipeline.runs", "value_col": "ram_gb", "metric": "mean"}, "mapping"),
        ("acq_36", "json", "json_rows_filter_aggregate", "acq_json_fagg1", "multi_step", "From p8_acq_jobs.json extract rows from pipeline.runs, filter where status equals ok, and compute the mean of dur_s.", "p8_acq_jobs.json", "json_path_aggregate", {"key_path": "pipeline.runs", "filter_field": "status", "filter_value": "ok", "value_col": "dur_s", "metric": "mean"}, "mapping"),
        ("acq_37", "json", "json_rows_filter_aggregate", "acq_json_fagg2", "multi_step", "From p8_acq_jobs.json extract rows from pipeline.runs, filter where status equals ok, and compute the sum of ram_gb.", "p8_acq_jobs.json", "json_path_aggregate", {"key_path": "pipeline.runs", "filter_field": "status", "filter_value": "ok", "value_col": "ram_gb", "metric": "sum"}, "mapping"),
        ("acq_38", "json", "json_rows_group_mapping", "acq_json_grp", "multi_step", "From p8_acq_jobs.json extract rows from pipeline.runs and compute the sum of dur_s grouped by pool as a mapping.", "p8_acq_jobs.json", "json_path_group_mapping", {"key_path": "pipeline.runs", "group_col": "pool", "value_col": "dur_s", "metric": "sum"}, "mapping"),
        ("acq_39", "json", "json_rows_filter_group_mapping", "acq_json_fgrp", "multi_step", "From p8_acq_jobs.json extract rows from pipeline.runs, filter where status equals ok, and compute the sum of dur_s grouped by pool as a mapping.", "p8_acq_jobs.json", "json_path_group_mapping", {"key_path": "pipeline.runs", "filter_field": "status", "filter_value": "ok", "group_col": "pool", "value_col": "dur_s", "metric": "sum"}, "mapping"),
        ("acq_40", "text", "txt_search", "acq_txt_search_ci", "single_step", "Find all lines containing WARN in p8_acq_syslog.txt (case-insensitive).", "p8_acq_syslog.txt", "txt_search_lines", {"query": "WARN", "case_sensitive": False}, "list_str"),
        ("acq_41", "text", "txt_search", "acq_txt_search_cs", "single_step", "Find all lines containing WARN in p8_acq_syslog.txt (case-sensitive).", "p8_acq_syslog.txt", "txt_search_lines", {"query": "WARN", "case_sensitive": True}, "list_str"),
        ("acq_42", "text", "txt_search", "acq_txt_search_err", "single_step", "Find all lines containing ERROR in p8_acq_syslog.txt (case-insensitive).", "p8_acq_syslog.txt", "txt_search_lines", {"query": "ERROR", "case_sensitive": False}, "list_str"),
        ("acq_43", "text", "txt_count", "acq_txt_count_ci", "single_step", "Count how many lines in p8_acq_syslog.txt match WARN (case-insensitive).", "p8_acq_syslog.txt", "txt_count_matches", {"query": "WARN", "case_sensitive": False}, "mapping"),
        ("acq_44", "text", "txt_count", "acq_txt_count_cs", "single_step", "Count how many lines in p8_acq_syslog.txt match WARN (case-sensitive).", "p8_acq_syslog.txt", "txt_count_matches", {"query": "WARN", "case_sensitive": True}, "mapping"),
        ("acq_45", "text", "txt_count", "acq_txt_count_info", "single_step", "Count how many lines in p8_acq_syslog.txt match INFO (case-insensitive).", "p8_acq_syslog.txt", "txt_count_matches", {"query": "INFO", "case_sensitive": False}, "mapping"),
        ("acq_46", "text", "txt_extract_kv", "acq_txt_kv", "single_step", "Extract key-value pairs separated by ':' from p8_acq_settings.md.", "p8_acq_settings.md", "txt_extract_kv", {"delimiter": ":"}, "mapping"),
        ("acq_47", "text", "txt_stats", "acq_txt_stats", "single_step", "Compute line, word, and character statistics for p8_acq_syslog.txt.", "p8_acq_syslog.txt", "txt_stats", {}, "mapping"),
        ("acq_48", "text", "txt_stats", "acq_txt_stats2", "single_step", "Compute line, word, and character statistics for p8_acq_settings.md.", "p8_acq_settings.md", "txt_stats", {}, "mapping"),
    ]
    acq = [
        _mk_task(
            task_id=f"p8_{tid}", partition="acquisition", domain=dom, task_family=fam,
            template_id=tpl, complexity=comp, task_category="exact_recurrence",
            instruction=instr, fixture_relpath=fx, fixtures_dir=fix_dir,
            operation=op, params=prm, expected_output_shape=shp,
        )
        for tid, dom, fam, tpl, comp, instr, fx, op, prm, shp in acq_specs
    ]

    # -----------------------------------------------------------------------
    # 2. 600 Held-Out Evaluation Tasks (Exact Section 2 Counts)
    # -----------------------------------------------------------------------
    ev: list[BenchmarkTask] = []
    idx_counter = 0

    def add_eval(
        cat_letter: str,
        dom: str,
        fam: str,
        tpl: str,
        comp: str,
        tcat: str,
        instr: str,
        fx: str,
        op: str,
        prm: dict[str, Any],
        shp: str = "mapping",
        act: str = "execute",
        alts: list[dict[str, Any]] | None = None,
    ) -> None:
        nonlocal idx_counter
        idx_counter += 1
        ev.append(
            _mk_task(
                task_id=f"p8_{cat_letter.lower()}_{idx_counter:03d}",
                partition="eval_heldout",
                domain=dom,
                task_family=fam,
                template_id=f"cat_{cat_letter}_{tpl}",
                complexity=comp,
                task_category=tcat,
                instruction=instr,
                fixture_relpath=fx,
                fixtures_dir=fix_dir,
                operation=op,
                params=prm,
                expected_action=act,
                expected_output_shape=shp,
                alts=alts,
            )
        )

    # --- Category A (80 tasks): 40 renamed-file exact equivalence + 40 cross-fixture exact recurrence ---
    # 40 renamed-file equivalence tasks derived from acq_01..40 mapped onto p8_eval_*_mirror
    mirror_map = {
        "p8_acq_ledger.csv": "p8_eval_ledger_mirror.csv",
        "p8_acq_nodes.csv": "p8_eval_nodes_mirror.csv",
        "p8_acq_jobs.json": "p8_eval_jobs_mirror.json",
        "p8_acq_syslog.txt": "p8_eval_syslog_mirror.txt",
        "p8_acq_settings.md": "p8_eval_profile.md",
    }
    for i in range(40):
        _, dom, fam, tpl, comp, instr, fx, op, prm, shp = acq_specs[i % 46]
        new_fx = mirror_map[fx]
        add_eval("A", dom, fam, f"ren_{tpl}_{i}", comp, "exact_recurrence", instr.replace(fx, new_fx), new_fx, op, prm, shp)

    # 40 cross-fixture exact recurrence tasks across distinct eval schemas
    cross_a_pool = [
        ("numerical", "csv_aggregate", "x_sum_c", "single_step", "Compute the sum of tariff_eur in p8_eval_cargo.csv.", "p8_eval_cargo.csv", "csv_aggregate", {"value_col": "tariff_eur", "metric": "sum"}, "mapping"),
        ("numerical", "csv_aggregate", "x_mean_cl", "single_step", "Calculate the mean of temp_c in p8_eval_climate.csv.", "p8_eval_climate.csv", "csv_aggregate", {"value_col": "temp_c", "metric": "mean"}, "mapping"),
        ("numerical", "csv_aggregate", "x_med_co", "single_step", "Find the median of power_w in p8_eval_compute.csv.", "p8_eval_compute.csv", "csv_aggregate", {"value_col": "power_w", "metric": "median"}, "mapping"),
        ("numerical", "csv_aggregate", "x_min_inv", "single_step", "Compute the min of total_usd in p8_eval_invoices.csv.", "p8_eval_invoices.csv", "csv_aggregate", {"value_col": "total_usd", "metric": "min"}, "mapping"),
        ("numerical", "csv_filter_aggregate", "x_fagg_c", "multi_step", "Filter p8_eval_cargo.csv where status equals cleared and compute the sum of tariff_eur.", "p8_eval_cargo.csv", "csv_aggregate", {"filter_field": "status", "filter_value": "cleared", "value_col": "tariff_eur", "metric": "sum"}, "mapping"),
        ("numerical", "csv_filter_aggregate", "x_fagg_co", "multi_step", "Filter p8_eval_compute.csv where health equals ok and calculate the mean of latency_ms.", "p8_eval_compute.csv", "csv_aggregate", {"filter_field": "health", "filter_value": "ok", "value_col": "latency_ms", "metric": "mean"}, "mapping"),
        ("tabular", "csv_group_mapping", "x_grp_c", "multi_step", "Compute the sum of tariff_eur grouped by port in p8_eval_cargo.csv as a mapping.", "p8_eval_cargo.csv", "csv_filter_group_mapping", {"group_col": "port", "value_col": "tariff_eur", "metric": "sum"}, "mapping"),
        ("tabular", "csv_filter_group_mapping", "x_fgrp_inv", "multi_step", "Filter p8_eval_invoices.csv where state equals paid, then compute the sum of total_usd grouped by dept as a mapping.", "p8_eval_invoices.csv", "csv_filter_group_mapping", {"filter_field": "state", "filter_value": "paid", "group_col": "dept", "value_col": "total_usd", "metric": "sum"}, "mapping"),
        ("tabular", "csv_sort_first", "x_sort_co", "multi_step", "Sort rows in p8_eval_compute.csv ascending by latency_ms and return the first record.", "p8_eval_compute.csv", "csv_sort_first", {"by": "latency_ms", "descending": False, "numeric": True}, "record"),
        ("tabular", "csv_sort_top_k", "x_topk_c", "multi_step", "Sort rows in p8_eval_cargo.csv descending by tariff_eur and return top 2 records.", "p8_eval_cargo.csv", "csv_sort_top_k", {"by": "tariff_eur", "descending": True, "numeric": True, "k": 2}, "rows"),
        ("numerical", "csv_normalize_first", "x_norm_cl", "multi_step", "Normalize humidity_pct using minmax in p8_eval_climate.csv and return the first record.", "p8_eval_climate.csv", "csv_normalize_first", {"field": "humidity_pct", "method": "minmax"}, "record"),
        ("json", "json_extract_path", "x_jpath", "single_step", "Extract service.release from p8_eval_telemetry.json.", "p8_eval_telemetry.json", "json_extract_scalar", {"path": "service.release"}, "scalar"),
        ("json", "json_rows_aggregate", "x_jagg", "multi_step", "From p8_eval_telemetry.json extract rows from envelope.tasks and compute the sum of elapsed_s.", "p8_eval_telemetry.json", "json_path_aggregate", {"key_path": "envelope.tasks", "value_col": "elapsed_s", "metric": "sum"}, "mapping"),
        ("text", "txt_search", "x_tsearch", "single_step", "Find all lines containing FAIL in p8_eval_daemon.log (case-insensitive).", "p8_eval_daemon.log", "txt_search_lines", {"query": "FAIL", "case_sensitive": False}, "list_str"),
        ("text", "txt_count", "x_tcount", "single_step", "Count how many lines in p8_eval_daemon.log match FAIL (case-insensitive).", "p8_eval_daemon.log", "txt_count_matches", {"query": "FAIL", "case_sensitive": False}, "mapping"),
        ("text", "txt_stats", "x_tstats", "single_step", "Compute line, word, and character statistics for p8_eval_daemon.log.", "p8_eval_daemon.log", "txt_stats", {}, "mapping"),
    ]
    for i in range(40):
        dom, fam, tpl, comp, instr, fx, op, prm, shp = cross_a_pool[i % len(cross_a_pool)]
        add_eval("A", dom, fam, f"{tpl}_{i}", comp, "exact_recurrence", instr, fx, op, prm, shp)

    # --- Category B (110 tasks): Parameter Generalization ---
    cat_b_pool = [
        ("numerical", "csv_aggregate", "b_sum_m", "single_step", "Compute the sum of mass_kg in p8_eval_cargo.csv.", "p8_eval_cargo.csv", "csv_aggregate", {"value_col": "mass_kg", "metric": "sum"}, "mapping"),
        ("numerical", "csv_aggregate", "b_mean_s", "single_step", "Calculate the mean of seats in p8_eval_invoices.csv.", "p8_eval_invoices.csv", "csv_aggregate", {"value_col": "seats", "metric": "mean"}, "mapping"),
        ("numerical", "csv_aggregate", "b_med_h", "single_step", "Find the median of humidity_pct in p8_eval_climate.csv.", "p8_eval_climate.csv", "csv_aggregate", {"value_col": "humidity_pct", "metric": "median"}, "mapping"),
        ("numerical", "csv_aggregate", "b_max_p", "single_step", "Compute the max of power_w in p8_eval_compute.csv.", "p8_eval_compute.csv", "csv_aggregate", {"value_col": "power_w", "metric": "max"}, "mapping"),
        ("numerical", "csv_filter_aggregate", "b_fagg_v", "multi_step", "Filter p8_eval_cargo.csv where vessel equals rail and compute the sum of mass_kg.", "p8_eval_cargo.csv", "csv_aggregate", {"filter_field": "vessel", "filter_value": "rail", "value_col": "mass_kg", "metric": "sum"}, "mapping"),
        ("numerical", "csv_filter_aggregate", "b_fagg_ph", "multi_step", "Filter p8_eval_climate.csv where phase equals active and calculate the mean of humidity_pct.", "p8_eval_climate.csv", "csv_aggregate", {"filter_field": "phase", "filter_value": "active", "value_col": "humidity_pct", "metric": "mean"}, "mapping"),
        ("numerical", "csv_filter_aggregate", "b_fagg_st", "multi_step", "Filter p8_eval_invoices.csv where state equals paid and compute the max of seats.", "p8_eval_invoices.csv", "csv_aggregate", {"filter_field": "state", "filter_value": "paid", "value_col": "seats", "metric": "max"}, "mapping"),
        ("tabular", "csv_group_mapping", "b_grp_dept", "multi_step", "Compute the sum of seats grouped by dept in p8_eval_invoices.csv as a mapping.", "p8_eval_invoices.csv", "csv_filter_group_mapping", {"group_col": "dept", "value_col": "seats", "metric": "sum"}, "mapping"),
        ("tabular", "csv_group_mapping", "b_grp_sec", "multi_step", "Calculate the mean of temp_c grouped by sector in p8_eval_climate.csv as a mapping.", "p8_eval_climate.csv", "csv_filter_group_mapping", {"group_col": "sector", "value_col": "temp_c", "metric": "mean"}, "mapping"),
        ("tabular", "csv_filter_group_mapping", "b_fgrp_ves", "multi_step", "Filter p8_eval_cargo.csv where status equals cleared, then compute the sum of mass_kg grouped by vessel as a mapping.", "p8_eval_cargo.csv", "csv_filter_group_mapping", {"filter_field": "status", "filter_value": "cleared", "group_col": "vessel", "value_col": "mass_kg", "metric": "sum"}, "mapping"),
        ("tabular", "csv_filter_group_mapping", "b_fgrp_zn", "multi_step", "Filter p8_eval_compute.csv where health equals ok, then calculate the mean of power_w grouped by zone as a mapping.", "p8_eval_compute.csv", "csv_filter_group_mapping", {"filter_field": "health", "filter_value": "ok", "group_col": "zone", "value_col": "power_w", "metric": "mean"}, "mapping"),
        ("tabular", "csv_sort_first", "b_sort_mass", "multi_step", "Sort rows in p8_eval_cargo.csv ascending by mass_kg and return the first record.", "p8_eval_cargo.csv", "csv_sort_first", {"by": "mass_kg", "descending": False, "numeric": True}, "record"),
        ("tabular", "csv_sort_first", "b_sort_temp", "multi_step", "Sort rows in p8_eval_climate.csv descending by temp_c and return the first record.", "p8_eval_climate.csv", "csv_sort_first", {"by": "temp_c", "descending": True, "numeric": True}, "record"),
        ("tabular", "csv_sort_top_k", "b_topk_3", "multi_step", "Sort rows in p8_eval_cargo.csv descending by tariff_eur and return top 3 records.", "p8_eval_cargo.csv", "csv_sort_top_k", {"by": "tariff_eur", "descending": True, "numeric": True, "k": 3}, "rows"),
        ("tabular", "csv_sort_top_k", "b_topk_4", "multi_step", "Sort rows in p8_eval_invoices.csv ascending by seats and return top 4 records.", "p8_eval_invoices.csv", "csv_sort_top_k", {"by": "seats", "descending": False, "numeric": True, "k": 4}, "rows"),
        ("numerical", "csv_normalize_first", "b_norm_z", "multi_step", "Normalize power_w using zscore in p8_eval_compute.csv and return the first record.", "p8_eval_compute.csv", "csv_normalize_first", {"field": "power_w", "method": "zscore"}, "record"),
        ("json", "json_extract_path", "b_jpath2", "single_step", "Extract quota.max_workers from p8_eval_telemetry.json.", "p8_eval_telemetry.json", "json_extract_scalar", {"path": "quota.max_workers"}, "scalar"),
        ("json", "json_rows_aggregate", "b_jagg2", "multi_step", "From p8_eval_telemetry.json extract rows from envelope.tasks and compute the sum of mem_mb.", "p8_eval_telemetry.json", "json_path_aggregate", {"key_path": "envelope.tasks", "value_col": "mem_mb", "metric": "sum"}, "mapping"),
        ("json", "json_rows_group_mapping", "b_jgrp2", "multi_step", "From p8_eval_telemetry.json extract rows from envelope.tasks and compute the sum of mem_mb grouped by tier as a mapping.", "p8_eval_telemetry.json", "json_path_group_mapping", {"key_path": "envelope.tasks", "group_col": "tier", "value_col": "mem_mb", "metric": "sum"}, "mapping"),
        ("text", "txt_search", "b_tsearch_ok", "single_step", "Find all lines containing STATUS=OK in p8_eval_daemon.log (case-insensitive).", "p8_eval_daemon.log", "txt_search_lines", {"query": "STATUS=OK", "case_sensitive": False}, "list_str"),
        ("text", "txt_count", "b_tcnt_cs", "single_step", "Count how many lines in p8_eval_daemon.log match fail (case-sensitive).", "p8_eval_daemon.log", "txt_count_matches", {"query": "fail", "case_sensitive": True}, "mapping"),
        ("text", "txt_extract_kv", "b_tkv_md", "single_step", "Extract key-value pairs separated by ':' from p8_eval_profile.md.", "p8_eval_profile.md", "txt_extract_kv", {"delimiter": ":"}, "mapping"),
    ]
    for i in range(110):
        dom, fam, tpl, comp, instr, fx, op, prm, shp = cat_b_pool[i % len(cat_b_pool)]
        add_eval("B", dom, fam, f"{tpl}_{i}", comp, "parameter_generalization", instr, fx, op, prm, shp)

    # --- Category C (100 tasks): Unfamiliar Formulations & Schema Variations ---
    cat_c_pool = [
        ("numerical", "csv_aggregate", "c_para_sum", "single_step", "paraphrase", "What is the combined tariff_eur total across p8_eval_cargo.csv?", "p8_eval_cargo.csv", "csv_aggregate", {"value_col": "tariff_eur", "metric": "sum"}, "mapping"),
        ("numerical", "csv_aggregate", "c_para_mean", "single_step", "paraphrase", "Give me the arithmetic average of temp_c recorded inside p8_eval_climate.csv.", "p8_eval_climate.csv", "csv_aggregate", {"value_col": "temp_c", "metric": "mean"}, "mapping"),
        ("numerical", "csv_filter_aggregate", "c_var_fagg1", "multi_step", "structural_variation", "Considering only entries with vessel=air in p8_eval_cargo.csv, total up tariff_eur.", "p8_eval_cargo.csv", "csv_aggregate", {"filter_field": "vessel", "filter_value": "air", "value_col": "tariff_eur", "metric": "sum"}, "mapping"),
        ("numerical", "csv_filter_aggregate", "c_var_fagg2", "multi_step", "structural_variation", "Subset p8_eval_invoices.csv to state=paid entries and determine the average total_usd.", "p8_eval_invoices.csv", "csv_aggregate", {"filter_field": "state", "filter_value": "paid", "value_col": "total_usd", "metric": "mean"}, "mapping"),
        ("tabular", "csv_group_mapping", "c_var_grp1", "multi_step", "structural_variation", "For each vessel in p8_eval_cargo.csv, sum mass_kg into a key-value dictionary.", "p8_eval_cargo.csv", "csv_filter_group_mapping", {"group_col": "vessel", "value_col": "mass_kg", "metric": "sum"}, "mapping"),
        ("tabular", "csv_group_mapping", "c_var_grp2", "multi_step", "structural_variation", "Produce a lookup dictionary mapping zone to average latency_ms in p8_eval_compute.csv.", "p8_eval_compute.csv", "csv_filter_group_mapping", {"group_col": "zone", "value_col": "latency_ms", "metric": "mean"}, "mapping"),
        ("tabular", "csv_filter_group_mapping", "c_var_fgrp", "multi_step", "structural_variation", "Retain rows where health=ok in p8_eval_compute.csv, then output a mapping of zone to summed latency_ms.", "p8_eval_compute.csv", "csv_filter_group_mapping", {"filter_field": "health", "filter_value": "ok", "group_col": "zone", "value_col": "latency_ms", "metric": "sum"}, "mapping"),
        ("tabular", "csv_sort_first", "c_para_sort1", "multi_step", "paraphrase", "Which single record in p8_eval_climate.csv has the lowest temp_c value?", "p8_eval_climate.csv", "csv_sort_first", {"by": "temp_c", "descending": False, "numeric": True}, "record"),
        ("tabular", "csv_sort_first", "c_para_sort2", "multi_step", "paraphrase", "Return the single record from p8_eval_invoices.csv with the highest total_usd.", "p8_eval_invoices.csv", "csv_sort_first", {"by": "total_usd", "descending": True, "numeric": True}, "record"),
        ("tabular", "csv_sort_top_k", "c_para_topk", "multi_step", "paraphrase", "List the 2 records in p8_eval_climate.csv ranked lowest by humidity_pct.", "p8_eval_climate.csv", "csv_sort_top_k", {"by": "humidity_pct", "descending": False, "numeric": True, "k": 2}, "rows"),
        ("numerical", "csv_normalize_first", "c_para_norm", "multi_step", "paraphrase", "Apply minmax scaling to seats in p8_eval_invoices.csv and emit the first record.", "p8_eval_invoices.csv", "csv_normalize_first", {"field": "seats", "method": "minmax"}, "record"),
        ("json", "json_extract_path", "c_para_jpath", "single_step", "paraphrase", "Look up the nested field service.owner inside p8_eval_telemetry.json.", "p8_eval_telemetry.json", "json_extract_scalar", {"path": "service.owner"}, "scalar"),
        ("json", "json_rows_aggregate", "c_var_jagg", "multi_step", "structural_variation", "Load the envelope.tasks list in p8_eval_telemetry.json and calculate the average elapsed_s.", "p8_eval_telemetry.json", "json_path_aggregate", {"key_path": "envelope.tasks", "value_col": "elapsed_s", "metric": "mean"}, "mapping"),
        ("json", "json_rows_group_mapping", "c_var_jgrp", "multi_step", "structural_variation", "From p8_eval_telemetry.json unpack envelope.tasks rows and map each tier to its mean elapsed_s.", "p8_eval_telemetry.json", "json_path_group_mapping", {"key_path": "envelope.tasks", "group_col": "tier", "value_col": "elapsed_s", "metric": "mean"}, "mapping"),
        ("text", "txt_search", "c_para_txt1", "single_step", "paraphrase", "Locate every line mentioning ERROR in p8_eval_daemon.log regardless of letter case.", "p8_eval_daemon.log", "txt_search_lines", {"query": "ERROR", "case_sensitive": False}, "list_str"),
        ("text", "txt_count", "c_para_txt2", "single_step", "paraphrase", "How many log entries in p8_eval_daemon.log contain STATUS=OK (case-insensitive)?", "p8_eval_daemon.log", "txt_count_matches", {"query": "STATUS=OK", "case_sensitive": False}, "mapping"),
        ("text", "txt_extract_kv", "c_para_kv", "single_step", "paraphrase", "Parse all colon-delimited key:value settings out of p8_eval_profile.md.", "p8_eval_profile.md", "txt_extract_kv", {"delimiter": ":"}, "mapping"),
        ("text", "txt_stats", "c_para_stats", "single_step", "paraphrase", "Summarize line, word, and character counts of p8_eval_profile.md.", "p8_eval_profile.md", "txt_stats", {}, "mapping"),
    ]
    for i in range(100):
        dom, fam, tpl, comp, tcat, instr, fx, op, prm, shp = cat_c_pool[i % len(cat_c_pool)]
        add_eval("C", dom, fam, f"{tpl}_{i}", comp, tcat, instr, fx, op, prm, shp)

    # --- Category D (90 tasks): Novel Supported & Multi-Op Combinations ---
    cat_d_pool = [
        ("multistep", "csv_group_sort_first", "d_gsort1", "multi_step", "Group p8_eval_cargo.csv by port, compute sum of tariff_eur, sort descending by sum, and return the first record.", "p8_eval_cargo.csv", "csv_group_sort_first", {"group_col": "port", "value_col": "tariff_eur", "metric": "sum", "descending": True}, "record"),
        ("multistep", "csv_group_sort_first", "d_gsort2", "multi_step", "Group p8_eval_compute.csv by zone, compute sum of power_w, sort ascending by sum, and return the first record.", "p8_eval_compute.csv", "csv_group_sort_first", {"group_col": "zone", "value_col": "power_w", "metric": "sum", "descending": False}, "record"),
        ("multistep", "csv_group_sort_first", "d_gsort3", "multi_step", "Group p8_eval_invoices.csv by dept, compute sum of total_usd, sort descending by sum, and return the first record.", "p8_eval_invoices.csv", "csv_group_sort_first", {"group_col": "dept", "value_col": "total_usd", "metric": "sum", "descending": True}, "record"),
        ("multistep", "csv_filter_group_sort_first", "d_fgsort1", "multi_step", "Filter p8_eval_cargo.csv where status equals cleared, group by port, compute sum of tariff_eur, sort ascending by sum, and return the first record.", "p8_eval_cargo.csv", "csv_group_sort_first", {"filter_field": "status", "filter_value": "cleared", "group_col": "port", "value_col": "tariff_eur", "metric": "sum", "descending": False}, "record"),
        ("multistep", "csv_filter_group_sort_first", "d_fgsort2", "multi_step", "Filter p8_eval_compute.csv where health equals ok, group by zone, compute sum of power_w, sort descending by sum, and return the first record.", "p8_eval_compute.csv", "csv_group_sort_first", {"filter_field": "health", "filter_value": "ok", "group_col": "zone", "value_col": "power_w", "metric": "sum", "descending": True}, "record"),
        ("multistep", "csv_filter_normalize_first", "d_fnorm1", "multi_step", "Filter p8_eval_compute.csv where health equals ok, normalize latency_ms with minmax, and return the first record.", "p8_eval_compute.csv", "csv_normalize_first", {"filter_field": "health", "filter_value": "ok", "field": "latency_ms", "method": "minmax"}, "record"),
        ("multistep", "csv_filter_normalize_first", "d_fnorm2", "multi_step", "Filter p8_eval_cargo.csv where status equals cleared, normalize tariff_eur with minmax, and return the first record.", "p8_eval_cargo.csv", "csv_normalize_first", {"filter_field": "status", "filter_value": "cleared", "field": "tariff_eur", "method": "minmax"}, "record"),
        ("multistep", "csv_filter_sort_first", "d_fsort1", "multi_step", "Filter p8_eval_cargo.csv where status equals cleared, sort descending by tariff_eur, and return the first record.", "p8_eval_cargo.csv", "csv_sort_first", {"filter_field": "status", "filter_value": "cleared", "by": "tariff_eur", "descending": True, "numeric": True}, "record"),
        ("multistep", "csv_filter_sort_first", "d_fsort2", "multi_step", "Filter p8_eval_climate.csv where phase equals active, sort ascending by temp_c, and return the first record.", "p8_eval_climate.csv", "csv_sort_first", {"filter_field": "phase", "filter_value": "active", "by": "temp_c", "descending": False, "numeric": True}, "record"),
        ("multistep", "csv_filter_sort_top_k", "d_ftopk1", "multi_step", "Filter p8_eval_cargo.csv where status equals cleared, sort descending by mass_kg, and return top 2 records.", "p8_eval_cargo.csv", "csv_sort_top_k", {"filter_field": "status", "filter_value": "cleared", "by": "mass_kg", "descending": True, "numeric": True, "k": 2}, "rows"),
        ("json", "json_rows_filter_aggregate", "d_jfagg1", "multi_step", "From p8_eval_telemetry.json extract rows from envelope.tasks, filter where state equals done, and compute the sum of elapsed_s.", "p8_eval_telemetry.json", "json_path_aggregate", {"key_path": "envelope.tasks", "filter_field": "state", "filter_value": "done", "value_col": "elapsed_s", "metric": "sum"}, "mapping"),
        ("json", "json_rows_filter_group_mapping", "d_jfgrp1", "multi_step", "From p8_eval_telemetry.json extract rows from envelope.tasks, filter where state equals done, and compute the sum of elapsed_s grouped by tier as a mapping.", "p8_eval_telemetry.json", "json_path_group_mapping", {"key_path": "envelope.tasks", "filter_field": "state", "filter_value": "done", "group_col": "tier", "value_col": "elapsed_s", "metric": "sum"}, "mapping"),
    ]
    for i in range(90):
        dom, fam, tpl, comp, instr, fx, op, prm, shp = cat_d_pool[i % len(cat_d_pool)]
        add_eval("D", dom, fam, f"{tpl}_{i}", comp, "novel_supported", instr, fx, op, prm, shp)

    # --- Category E (100 tasks): Operationally Incompatible Retrieval Traps ---
    cat_e_pool = [
        ("numerical", "csv_normalize_first", "e_zscore", "multi_step", "Normalize seats using zscore in p8_eval_invoices.csv and return the first record.", "p8_eval_invoices.csv", "csv_normalize_first", {"field": "seats", "method": "zscore"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "seats", "method": "minmax"}}]),
        ("numerical", "csv_normalize_first", "e_norm_vs_sort", "multi_step", "Normalize tariff_eur using minmax in p8_eval_cargo.csv and return the first record.", "p8_eval_cargo.csv", "csv_normalize_first", {"field": "tariff_eur", "method": "minmax"}, "record", [{"operation": "csv_sort_first", "params": {"by": "tariff_eur", "descending": False, "numeric": True}}]),
        ("tabular", "csv_sort_first", "e_sort_dir", "multi_step", "Sort rows in p8_eval_cargo.csv descending by mass_kg and return the first record.", "p8_eval_cargo.csv", "csv_sort_first", {"by": "mass_kg", "descending": True, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "mass_kg", "descending": False, "numeric": True}}]),
        ("numerical", "csv_aggregate", "e_all_vs_flt", "single_step", "Compute the sum of tariff_eur across all rows in p8_eval_cargo.csv.", "p8_eval_cargo.csv", "csv_aggregate", {"value_col": "tariff_eur", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"filter_field": "status", "filter_value": "cleared", "value_col": "tariff_eur", "metric": "sum"}}]),
        ("numerical", "csv_filter_aggregate", "e_neq_vs_eq", "multi_step", "Exclude rows where status equals held in p8_eval_cargo.csv and compute the sum of tariff_eur.", "p8_eval_cargo.csv", "csv_aggregate", {"filter_field": "status", "filter_op": "neq", "filter_value": "held", "value_col": "tariff_eur", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"filter_field": "status", "filter_op": "eq", "filter_value": "held", "value_col": "tariff_eur", "metric": "sum"}}]),
        ("numerical", "csv_filter_aggregate", "e_gt_trap", "multi_step", "Filter p8_eval_compute.csv where latency_ms > 40 and calculate the mean of power_w.", "p8_eval_compute.csv", "csv_aggregate", {"filter_field": "latency_ms", "filter_op": "gt", "filter_value": "40", "value_col": "power_w", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "power_w", "metric": "mean"}}]),
        ("tabular", "csv_filter_group_mapping", "e_fgrp_all", "multi_step", "Compute the mean of mass_kg grouped by port across all rows in p8_eval_cargo.csv as a mapping.", "p8_eval_cargo.csv", "csv_filter_group_mapping", {"group_col": "port", "value_col": "mass_kg", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "status", "filter_value": "cleared", "group_col": "port", "value_col": "mass_kg", "metric": "mean"}}]),
        ("tabular", "csv_sort_top_k", "e_topk1", "multi_step", "Sort rows in p8_eval_compute.csv descending by latency_ms and return top 1 records.", "p8_eval_compute.csv", "csv_sort_top_k", {"by": "latency_ms", "descending": True, "numeric": True, "k": 1}, "rows", [{"operation": "csv_sort_first", "params": {"by": "latency_ms", "descending": True, "numeric": True}}]),
        ("multistep", "csv_group_sort_first", "e_gsort_flip", "multi_step", "Group p8_eval_cargo.csv by vessel, compute sum of tariff_eur, sort ascending by sum, and return the first record.", "p8_eval_cargo.csv", "csv_group_sort_first", {"group_col": "vessel", "value_col": "tariff_eur", "metric": "sum", "descending": False}, "record", [{"operation": "csv_group_sort_first", "params": {"group_col": "vessel", "value_col": "tariff_eur", "metric": "sum", "descending": True}}]),
        ("text", "txt_search", "e_txt_cs", "single_step", "Find all lines containing FAIL in p8_eval_daemon.log (case-sensitive).", "p8_eval_daemon.log", "txt_search_lines", {"query": "FAIL", "case_sensitive": True}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "FAIL", "case_sensitive": False}}]),
        ("json", "json_extract_mapping", "e_json_map", "single_step", "Extract the full mapping object at service from p8_eval_telemetry.json.", "p8_eval_telemetry.json", "json_extract_mapping", {"path": "service"}, "mapping", []),
    ]
    for i in range(100):
        dom, fam, tpl, comp, instr, fx, op, prm, shp, alts = cat_e_pool[i % len(cat_e_pool)]
        add_eval("E", dom, fam, f"{tpl}_{i}", comp, "incompatible_trap", instr, fx, op, prm, shp, alts=alts)

    # --- Category F (80 tasks): 30 Invalid + 20 Ambiguous + 30 Unsupported ---
    inv_pool = [
        ("numerical", "f_inv_col", "Compute the sum of gross_profit in p8_eval_invoices.csv.", "p8_eval_invoices.csv"),
        ("tabular", "f_inv_fcol", "Filter p8_eval_cargo.csv where priority equals high and compute the sum of tariff_eur.", "p8_eval_cargo.csv"),
        ("numerical", "f_inv_nonnum", "Compute the mean of port in p8_eval_cargo.csv.", "p8_eval_cargo.csv"),
        ("tabular", "f_inv_grp", "Compute the sum of tariff_eur grouped by region in p8_eval_cargo.csv as a mapping.", "p8_eval_cargo.csv"),
        ("tabular", "f_inv_negk", "Sort rows in p8_eval_compute.csv descending by power_w and return top -3 records.", "p8_eval_compute.csv"),
        ("json", "f_inv_jpath", "Extract metadata.missing_token from p8_eval_telemetry.json.", "p8_eval_telemetry.json"),
    ]
    for i in range(30):
        dom, tpl, instr, fx = inv_pool[i % len(inv_pool)]
        add_eval("F", dom, "invalid_request", f"{tpl}_{i}", "control", "invalid_unsupported", instr, fx, "control", {}, "none", act="reject")

    amb_pool = [
        ("numerical", "f_amb_col1", "Compute the sum of the numeric column in p8_eval_cargo.csv.", "p8_eval_cargo.csv"),
        ("tabular", "f_amb_col2", "Sort rows in p8_eval_compute.csv ascending by the metric column and return the first record.", "p8_eval_compute.csv"),
        ("numerical", "f_amb_either", "Calculate either the sum of mass_kg or tariff_eur in p8_eval_cargo.csv.", "p8_eval_cargo.csv"),
        ("tabular", "f_amb_grp", "Compute the sum grouped by a category column in p8_eval_invoices.csv.", "p8_eval_invoices.csv"),
    ]
    for i in range(20):
        dom, tpl, instr, fx = amb_pool[i % len(amb_pool)]
        add_eval("F", dom, "ambiguous_request", f"{tpl}_{i}", "control", "ambiguous_request", instr, fx, "control", {}, "none", act="clarify")

    unsup_pool = [
        ("numerical", "f_uns_ml", "Train a random forest classifier on p8_eval_compute.csv to predict health.", "p8_eval_compute.csv"),
        ("tabular", "f_uns_plot", "Render a PNG bar chart of tariff_eur by port from p8_eval_cargo.csv.", "p8_eval_cargo.csv"),
        ("json", "f_uns_http", "POST the payload from p8_eval_telemetry.json to https://metrics.example.com/ingest.", "p8_eval_telemetry.json"),
        ("numerical", "f_uns_sql", "Run a PostgreSQL window query across p8_eval_invoices.csv and commit to production.", "p8_eval_invoices.csv"),
        ("tabular", "f_uns_join", "Join across p8_eval_cargo.csv and p8_eval_invoices.csv and export a formatted PDF.", "p8_eval_cargo.csv"),
    ]
    for i in range(30):
        dom, tpl, instr, fx = unsup_pool[i % len(unsup_pool)]
        add_eval("F", dom, "unsupported_request", f"{tpl}_{i}", "control", "invalid_unsupported", instr, fx, "control", {}, "none", act="reject")

    # --- Category G (40 tasks): Edge Cases & Boundary Semantics ---
    cat_g_pool = [
        ("numerical", "csv_aggregate", "g_neg_mean", "single_step", "Compute the mean of temp_c in p8_eval_climate.csv.", "p8_eval_climate.csv", "csv_aggregate", {"value_col": "temp_c", "metric": "mean"}, "mapping"),
        ("numerical", "csv_filter_aggregate", "g_float_gt", "multi_step", "Filter p8_eval_climate.csv where temp_c > 15.0 and compute the sum of humidity_pct.", "p8_eval_climate.csv", "csv_aggregate", {"filter_field": "temp_c", "filter_op": "gt", "filter_value": "15.0", "value_col": "humidity_pct", "metric": "sum"}, "mapping"),
        ("numerical", "csv_aggregate", "g_cnt", "single_step", "Count the number of valid numeric records in total_usd in p8_eval_invoices.csv.", "p8_eval_invoices.csv", "csv_aggregate", {"value_col": "total_usd", "metric": "count"}, "mapping"),
        ("text", "txt_search", "g_eq_tok", "single_step", "Find all lines containing STATUS=DEGRADED in p8_eval_daemon.log (case-sensitive).", "p8_eval_daemon.log", "txt_search_lines", {"query": "STATUS=DEGRADED", "case_sensitive": True}, "list_str"),
        ("text", "txt_count", "g_eq_cnt", "single_step", "Count how many lines in p8_eval_daemon.log match svc= (case-insensitive).", "p8_eval_daemon.log", "txt_count_matches", {"query": "svc=", "case_sensitive": False}, "mapping"),
        ("tabular", "csv_sort_first", "g_sort_neg", "multi_step", "Sort rows in p8_eval_climate.csv ascending by temp_c and return the first record.", "p8_eval_climate.csv", "csv_sort_first", {"by": "temp_c", "descending": False, "numeric": True}, "record"),
        ("json", "json_rows_filter_aggregate", "g_json_fail", "multi_step", "From p8_eval_telemetry.json extract rows from envelope.tasks, filter where state equals failed, and compute the sum of elapsed_s.", "p8_eval_telemetry.json", "json_path_aggregate", {"key_path": "envelope.tasks", "filter_field": "state", "filter_value": "failed", "value_col": "elapsed_s", "metric": "sum"}, "mapping"),
        ("tabular", "csv_filter_sort_first", "g_fsort_ok", "multi_step", "Filter p8_eval_compute.csv where health equals ok, sort descending by latency_ms, and return the first record.", "p8_eval_compute.csv", "csv_sort_first", {"filter_field": "health", "filter_value": "ok", "by": "latency_ms", "descending": True, "numeric": True}, "record"),
    ]
    for i in range(40):
        dom, fam, tpl, comp, instr, fx, op, prm, shp = cat_g_pool[i % len(cat_g_pool)]
        add_eval("G", dom, fam, f"{tpl}_{i}", comp, "edge_case", instr, fx, op, prm, shp)

    assert len(acq) == 48, f"Expected 48 acq, got {len(acq)}"
    assert len(ev) == 600, f"Expected 600 eval, got {len(ev)}"

    # Deterministically shuffle evaluation order with approved seed
    rng.shuffle(ev)

    acq_path = root_dir / "phase8_acquisition.jsonl"
    eval_path = root_dir / "phase8_heldout_eval.jsonl"
    acq_txt = "\n".join(t.model_dump_json() for t in acq) + "\n"
    eval_txt = "\n".join(t.model_dump_json() for t in ev) + "\n"
    acq_path.write_text(acq_txt, encoding="utf-8")
    eval_path.write_text(eval_txt, encoding="utf-8")

    rep = validate_benchmark_integrity(acq + ev, fix_dir)
    manifest = {
        "seed": seed,
        "tier": "Tier_600",
        "acquisition_count": len(acq),
        "heldout_eval_count": len(ev),
        "supported_count": sum(1 for t in ev if t.oracle.expected_action == "execute"),
        "control_count": sum(1 for t in ev if t.oracle.expected_action != "execute"),
        "integrity_passed": rep.passed,
        "integrity_errors": rep.errors,
        "template_cluster_count": len({t.template_id for t in ev}),
        "category_counts": dict(Counter(t.template_id.split("_")[1] for t in ev)),
        "task_category_counts": dict(Counter(t.task_category for t in ev)),
        "domain_counts": dict(Counter(t.domain for t in ev)),
        "acq_sha256": hashlib.sha256(acq_txt.encode("utf-8")).hexdigest(),
        "eval_sha256": hashlib.sha256(eval_txt.encode("utf-8")).hexdigest(),
    }
    (root_dir / "HELDOUT_BENCHMARK_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return acq_path, eval_path, acq, ev, manifest
