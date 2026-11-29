"""Phase 6B controlled development-only pilot benchmark (32 acquisition + 120 pilot eval + 20 online stream)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from benchmark.oracle import compute_reference_output
from benchmark.schema import BenchmarkTask, OracleSpec
from benchmark.validator import validate_benchmark_integrity


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _task(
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


def _materialize_fixtures(fix_dir: Path) -> None:
    fix_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint Acquisition Fixtures (Phase 6)
    _write_csv(
        fix_dir / "p6_acq_orders.csv",
        ["order_id", "hub", "channel", "status", "items", "revenue"],
        [
            {"order_id": "O1", "hub": "west", "channel": "web", "status": "shipped", "items": "3", "revenue": "140.0"},
            {"order_id": "O2", "hub": "west", "channel": "app", "status": "hold", "items": "7", "revenue": "320.0"},
            {"order_id": "O3", "hub": "east", "channel": "web", "status": "shipped", "items": "5", "revenue": "210.0"},
            {"order_id": "O4", "hub": "east", "channel": "app", "status": "shipped", "items": "2", "revenue": "90.0"},
            {"order_id": "O5", "hub": "north", "channel": "web", "status": "shipped", "items": "9", "revenue": "460.0"},
            {"order_id": "O6", "hub": "north", "channel": "app", "status": "hold", "items": "4", "revenue": "185.0"},
        ],
    )
    _write_csv(
        fix_dir / "p6_acq_sensors.csv",
        ["sensor", "zone", "mode", "delay_ms", "power_w"],
        [
            {"sensor": "S1", "zone": "alpha", "mode": "active", "delay_ms": "48", "power_w": "18.5"},
            {"sensor": "S2", "zone": "beta", "mode": "active", "delay_ms": "12", "power_w": "9.0"},
            {"sensor": "S3", "zone": "gamma", "mode": "idle", "delay_ms": "85", "power_w": "27.0"},
            {"sensor": "S4", "zone": "beta", "mode": "active", "delay_ms": "31", "power_w": "14.0"},
            {"sensor": "S5", "zone": "alpha", "mode": "active", "delay_ms": "64", "power_w": "22.5"},
        ],
    )
    (fix_dir / "p6_acq_runtime.json").write_text(
        json.dumps(
            {
                "metadata": {"region": "us-east", "build": "4.2.0"},
                "tasks": [
                    {"tid": "T1", "queue": "fast", "state": "ok", "elapsed_s": 12.0},
                    {"tid": "T2", "queue": "fast", "state": "ok", "elapsed_s": 18.0},
                    {"tid": "T3", "queue": "batch", "state": "ok", "elapsed_s": 40.0},
                    {"tid": "T4", "queue": "batch", "state": "fail", "elapsed_s": 95.0},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (fix_dir / "p6_acq_events.txt").write_text(
        "ALERT: controller drift\nINFO: node ready\nALERT: buffer threshold hit\nDEBUG: loop 1\nwarn: retry scheduled\n",
        encoding="utf-8",
    )
    (fix_dir / "p6_acq_manifest.txt").write_text(
        "cluster_id: acq-09\ntier: staging\nowner: infra-team\nretention_days: 30\n",
        encoding="utf-8",
    )

    # Disjoint Pilot Evaluation Fixtures (distinct values, schemas, hashes)
    _write_csv(
        fix_dir / "p6_eval_shipments.csv",
        ["parcel", "depot", "carrier", "state", "weight_kg", "freight_eur"],
        [
            {"parcel": "P10", "depot": "berlin", "carrier": "rail", "state": "delivered", "weight_kg": "12", "freight_eur": "95.0"},
            {"parcel": "P11", "depot": "berlin", "carrier": "air", "state": "transit", "weight_kg": "5", "freight_eur": "210.0"},
            {"parcel": "P12", "depot": "lyon", "carrier": "rail", "state": "delivered", "weight_kg": "20", "freight_eur": "160.0"},
            {"parcel": "P13", "depot": "lyon", "carrier": "road", "state": "delivered", "weight_kg": "8", "freight_eur": "72.0"},
            {"parcel": "P14", "depot": "milan", "carrier": "air", "state": "delivered", "weight_kg": "15", "freight_eur": "340.0"},
            {"parcel": "P15", "depot": "milan", "carrier": "road", "state": "cancelled", "weight_kg": "30", "freight_eur": "110.0"},
            {"parcel": "P16", "depot": "zurich", "carrier": "rail", "state": "delivered", "weight_kg": "18", "freight_eur": "144.0"},
        ],
    )
    _write_csv(
        fix_dir / "p6_eval_telemetry.csv",
        ["rack", "cluster", "status", "rtt_ms", "watt_draw"],
        [
            {"rack": "R01", "cluster": "core", "status": "healthy", "rtt_ms": "19", "watt_draw": "310.0"},
            {"rack": "R02", "cluster": "edge", "status": "healthy", "rtt_ms": "7", "watt_draw": "145.0"},
            {"rack": "R03", "cluster": "core", "status": "degraded", "rtt_ms": "118", "watt_draw": "490.0"},
            {"rack": "R04", "cluster": "edge", "status": "healthy", "rtt_ms": "43", "watt_draw": "225.0"},
            {"rack": "R05", "cluster": "gpu", "status": "healthy", "rtt_ms": "61", "watt_draw": "640.0"},
            {"rack": "R06", "cluster": "gpu", "status": "healthy", "rtt_ms": "28", "watt_draw": "520.0"},
        ],
    )
    _write_csv(
        fix_dir / "p6_eval_thermal.csv",
        ["probe", "bay", "stage", "temp_c", "flow_lpm"],
        [
            {"probe": "TH1", "bay": "b1", "stage": "run", "temp_c": "-4.5", "flow_lpm": "14.2"},
            {"probe": "TH2", "bay": "b1", "stage": "run", "temp_c": "22.0", "flow_lpm": "19.8"},
            {"probe": "TH3", "bay": "b2", "stage": "standby", "temp_c": "38.5", "flow_lpm": "8.4"},
            {"probe": "TH4", "bay": "b2", "stage": "run", "temp_c": "11.2", "flow_lpm": "25.0"},
            {"probe": "TH5", "bay": "b3", "stage": "run", "temp_c": "47.0", "flow_lpm": "31.5"},
        ],
    )
    _write_csv(
        fix_dir / "p6_eval_billing.csv",
        ["acct", "division", "flag", "seat_count", "invoice_amt"],
        [
            {"acct": "A1", "division": "cloud", "flag": "cleared", "seat_count": "14", "invoice_amt": "420.0"},
            {"acct": "A2", "division": "cloud", "flag": "disputed", "seat_count": "26", "invoice_amt": "910.0"},
            {"acct": "A3", "division": "data", "flag": "cleared", "seat_count": "9", "invoice_amt": "275.0"},
            {"acct": "A4", "division": "data", "flag": "cleared", "seat_count": "18", "invoice_amt": "540.0"},
            {"acct": "A5", "division": "sec", "flag": "cleared", "seat_count": "32", "invoice_amt": "1120.0"},
        ],
    )
    (fix_dir / "p6_eval_pipeline.json").write_text(
        json.dumps(
            {
                "service": {"owner": "platform-eu", "release": "7.9.1"},
                "spec": {"retry_budget": 4},
                "envelope": {
                    "jobs": [
                        {"id": "JB1", "pool": "nvme", "status": "done", "runtime_s": 22.0, "mem_gb": 16},
                        {"id": "JB2", "pool": "nvme", "status": "done", "runtime_s": 38.0, "mem_gb": 24},
                        {"id": "JB3", "pool": "hdd", "status": "done", "runtime_s": 90.0, "mem_gb": 8},
                        {"id": "JB4", "pool": "hdd", "status": "failed", "runtime_s": 140.0, "mem_gb": 12},
                        {"id": "JB5", "pool": "gpu", "status": "done", "runtime_s": 55.0, "mem_gb": 48},
                    ]
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (fix_dir / "p6_eval_daemon.log").write_text(
        "STATUS=OK service=auth\nFAIL: socket reset\nfail: cache cold\nSTATUS=OK service=billing\nERROR: disk quota\nDEBUG: ping\nSTATUS=DEGRADED service=queue\n",
        encoding="utf-8",
    )
    (fix_dir / "p6_eval_profile.md").write_text(
        "cluster_tag: prod-eu-03\nstorage_backend: zfs\ncoordinator: apex\nmax_workers: 16\n",
        encoding="utf-8",
    )


def create_phase6_pilot_benchmark(
    root_dir: Path,
) -> tuple[Path, Path, Path, list[BenchmarkTask], list[BenchmarkTask], list[BenchmarkTask], dict[str, Any]]:
    """Materialize Phase 6 Pilot acquisition (32), pilot eval (120, Categories A-G), and online stream (20)."""
    root_dir = root_dir.resolve()
    fix_dir = root_dir / "fixtures"
    _materialize_fixtures(fix_dir)

    acq: list[BenchmarkTask] = [
        _task(task_id="p6_acq_01", partition="acquisition", domain="numerical", task_family="csv_aggregate", template_id="acq_csv_sum", complexity="single_step", task_category="exact_recurrence", instruction="Compute the sum of revenue in p6_acq_orders.csv.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_aggregate", params={"value_col": "revenue", "metric": "sum"}),
        _task(task_id="p6_acq_02", partition="acquisition", domain="numerical", task_family="csv_aggregate", template_id="acq_csv_mean", complexity="single_step", task_category="exact_recurrence", instruction="Calculate the mean of items in p6_acq_orders.csv.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_aggregate", params={"value_col": "items", "metric": "mean"}),
        _task(task_id="p6_acq_03", partition="acquisition", domain="numerical", task_family="csv_aggregate", template_id="acq_csv_median", complexity="single_step", task_category="exact_recurrence", instruction="Find the median of power_w in p6_acq_sensors.csv.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_aggregate", params={"value_col": "power_w", "metric": "median"}),
        _task(task_id="p6_acq_04", partition="acquisition", domain="numerical", task_family="csv_filter_aggregate", template_id="acq_csv_fagg_sum", complexity="multi_step", task_category="exact_recurrence", instruction="Filter p6_acq_orders.csv where status equals shipped and compute the sum of revenue.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_aggregate", params={"filter_field": "status", "filter_op": "eq", "filter_value": "shipped", "value_col": "revenue", "metric": "sum"}),
        _task(task_id="p6_acq_05", partition="acquisition", domain="numerical", task_family="csv_filter_aggregate", template_id="acq_csv_fagg_mean", complexity="multi_step", task_category="exact_recurrence", instruction="Filter p6_acq_sensors.csv where mode equals active and calculate the mean of delay_ms.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_aggregate", params={"filter_field": "mode", "filter_op": "eq", "filter_value": "active", "value_col": "delay_ms", "metric": "mean"}),
        _task(task_id="p6_acq_06", partition="acquisition", domain="numerical", task_family="csv_filter_aggregate", template_id="acq_csv_fagg_max", complexity="multi_step", task_category="exact_recurrence", instruction="Filter p6_acq_orders.csv where channel equals web and compute the max of items.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_aggregate", params={"filter_field": "channel", "filter_op": "eq", "filter_value": "web", "value_col": "items", "metric": "max"}),
        _task(task_id="p6_acq_07", partition="acquisition", domain="tabular", task_family="csv_group_mapping", template_id="acq_csv_grp_sum", complexity="multi_step", task_category="exact_recurrence", instruction="Compute the sum of revenue grouped by hub in p6_acq_orders.csv as a mapping.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_filter_group_mapping", params={"group_col": "hub", "value_col": "revenue", "metric": "sum"}),
        _task(task_id="p6_acq_08", partition="acquisition", domain="tabular", task_family="csv_group_mapping", template_id="acq_csv_grp_mean", complexity="multi_step", task_category="exact_recurrence", instruction="Calculate the mean of power_w grouped by zone in p6_acq_sensors.csv as a mapping.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_filter_group_mapping", params={"group_col": "zone", "value_col": "power_w", "metric": "mean"}),
        _task(task_id="p6_acq_09", partition="acquisition", domain="tabular", task_family="csv_filter_group_mapping", template_id="acq_csv_fgrp_sum", complexity="multi_step", task_category="exact_recurrence", instruction="Filter p6_acq_orders.csv where status equals shipped, then compute the sum of items grouped by hub as a mapping.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_filter_group_mapping", params={"filter_field": "status", "filter_op": "eq", "filter_value": "shipped", "group_col": "hub", "value_col": "items", "metric": "sum"}),
        _task(task_id="p6_acq_10", partition="acquisition", domain="tabular", task_family="csv_filter_group_mapping", template_id="acq_csv_fgrp_mean", complexity="multi_step", task_category="exact_recurrence", instruction="Filter p6_acq_sensors.csv where mode equals active, then calculate the mean of delay_ms grouped by zone as a mapping.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_filter_group_mapping", params={"filter_field": "mode", "filter_op": "eq", "filter_value": "active", "group_col": "zone", "value_col": "delay_ms", "metric": "mean"}),
        _task(task_id="p6_acq_11", partition="acquisition", domain="tabular", task_family="csv_sort_first", template_id="acq_csv_sort_asc", complexity="multi_step", task_category="exact_recurrence", instruction="Sort rows in p6_acq_sensors.csv ascending by delay_ms and return the first record.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_sort_first", params={"by": "delay_ms", "descending": False, "numeric": True}, expected_output_shape="record"),
        _task(task_id="p6_acq_12", partition="acquisition", domain="tabular", task_family="csv_sort_first", template_id="acq_csv_sort_desc", complexity="multi_step", task_category="exact_recurrence", instruction="Sort rows in p6_acq_orders.csv descending by revenue and return the first record.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_sort_first", params={"by": "revenue", "descending": True, "numeric": True}, expected_output_shape="record"),
        _task(task_id="p6_acq_13", partition="acquisition", domain="tabular", task_family="csv_filter_sort_first", template_id="acq_csv_fsort_desc", complexity="multi_step", task_category="exact_recurrence", instruction="Filter p6_acq_orders.csv where status equals shipped, sort descending by revenue, and return the first record.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_sort_first", params={"filter_field": "status", "filter_value": "shipped", "by": "revenue", "descending": True, "numeric": True}, expected_output_shape="record"),
        _task(task_id="p6_acq_14", partition="acquisition", domain="tabular", task_family="csv_sort_top_k", template_id="acq_csv_topk_desc", complexity="multi_step", task_category="exact_recurrence", instruction="Sort rows in p6_acq_sensors.csv descending by power_w and return top 2 records.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_sort_top_k", params={"by": "power_w", "descending": True, "numeric": True, "k": 2}, expected_output_shape="rows"),
        _task(task_id="p6_acq_15", partition="acquisition", domain="tabular", task_family="csv_sort_top_k", template_id="acq_csv_topk_asc", complexity="multi_step", task_category="exact_recurrence", instruction="Sort rows in p6_acq_sensors.csv ascending by delay_ms and return top 2 records.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_sort_top_k", params={"by": "delay_ms", "descending": False, "numeric": True, "k": 2}, expected_output_shape="rows"),
        _task(task_id="p6_acq_16", partition="acquisition", domain="numerical", task_family="csv_normalize_first", template_id="acq_csv_norm_mm", complexity="multi_step", task_category="exact_recurrence", instruction="Normalize delay_ms using minmax in p6_acq_sensors.csv and return the first record.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_normalize_first", params={"field": "delay_ms", "method": "minmax"}, expected_output_shape="record"),
        _task(task_id="p6_acq_17", partition="acquisition", domain="numerical", task_family="csv_normalize_first", template_id="acq_csv_norm_z", complexity="multi_step", task_category="exact_recurrence", instruction="Normalize power_w using zscore in p6_acq_sensors.csv and return the first record.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_normalize_first", params={"field": "power_w", "method": "zscore"}, expected_output_shape="record"),
        _task(task_id="p6_acq_18", partition="acquisition", domain="multistep", task_family="csv_filter_normalize_first", template_id="acq_csv_fnorm_mm", complexity="multi_step", task_category="exact_recurrence", instruction="Filter p6_acq_sensors.csv where mode equals active, normalize delay_ms with minmax, and return the first record.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_normalize_first", params={"filter_field": "mode", "filter_value": "active", "field": "delay_ms", "method": "minmax"}, expected_output_shape="record"),
        _task(task_id="p6_acq_19", partition="acquisition", domain="multistep", task_family="csv_group_sort_first", template_id="acq_csv_gsort_desc", complexity="multi_step", task_category="exact_recurrence", instruction="Group p6_acq_orders.csv by hub, compute sum of revenue, sort descending by sum, and return the first record.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_group_sort_first", params={"group_col": "hub", "value_col": "revenue", "metric": "sum", "descending": True}, expected_output_shape="record"),
        _task(task_id="p6_acq_20", partition="acquisition", domain="multistep", task_family="csv_filter_group_sort_first", template_id="acq_csv_fgsort_asc", complexity="multi_step", task_category="exact_recurrence", instruction="Filter p6_acq_orders.csv where status equals shipped, group by hub, compute sum of items, sort ascending by sum, and return the first record.", fixture_relpath="p6_acq_orders.csv", fixtures_dir=fix_dir, operation="csv_group_sort_first", params={"filter_field": "status", "filter_value": "shipped", "group_col": "hub", "value_col": "items", "metric": "sum", "descending": False}, expected_output_shape="record"),
        _task(task_id="p6_acq_21", partition="acquisition", domain="json", task_family="json_extract_path", template_id="acq_json_path", complexity="single_step", task_category="exact_recurrence", instruction="Extract metadata.build from p6_acq_runtime.json.", fixture_relpath="p6_acq_runtime.json", fixtures_dir=fix_dir, operation="json_extract_scalar", params={"path": "metadata.build"}, expected_output_shape="scalar"),
        _task(task_id="p6_acq_22", partition="acquisition", domain="json", task_family="json_rows_aggregate", template_id="acq_json_agg", complexity="multi_step", task_category="exact_recurrence", instruction="From p6_acq_runtime.json extract rows from tasks and compute the sum of elapsed_s.", fixture_relpath="p6_acq_runtime.json", fixtures_dir=fix_dir, operation="json_path_aggregate", params={"key_path": "tasks", "value_col": "elapsed_s", "metric": "sum"}),
        _task(task_id="p6_acq_23", partition="acquisition", domain="json", task_family="json_rows_filter_aggregate", template_id="acq_json_fagg", complexity="multi_step", task_category="exact_recurrence", instruction="From p6_acq_runtime.json extract rows from tasks, filter where state equals ok, and compute the mean of elapsed_s.", fixture_relpath="p6_acq_runtime.json", fixtures_dir=fix_dir, operation="json_path_aggregate", params={"key_path": "tasks", "filter_field": "state", "filter_value": "ok", "value_col": "elapsed_s", "metric": "mean"}),
        _task(task_id="p6_acq_24", partition="acquisition", domain="json", task_family="json_rows_group_mapping", template_id="acq_json_grp", complexity="multi_step", task_category="exact_recurrence", instruction="From p6_acq_runtime.json extract rows from tasks and compute the sum of elapsed_s grouped by queue as a mapping.", fixture_relpath="p6_acq_runtime.json", fixtures_dir=fix_dir, operation="json_path_group_mapping", params={"key_path": "tasks", "group_col": "queue", "value_col": "elapsed_s", "metric": "sum"}),
        _task(task_id="p6_acq_25", partition="acquisition", domain="json", task_family="json_rows_filter_group_mapping", template_id="acq_json_fgrp", complexity="multi_step", task_category="exact_recurrence", instruction="From p6_acq_runtime.json extract rows from tasks, filter where state equals ok, and compute the sum of elapsed_s grouped by queue as a mapping.", fixture_relpath="p6_acq_runtime.json", fixtures_dir=fix_dir, operation="json_path_group_mapping", params={"key_path": "tasks", "filter_field": "state", "filter_value": "ok", "group_col": "queue", "value_col": "elapsed_s", "metric": "sum"}),
        _task(task_id="p6_acq_26", partition="acquisition", domain="text", task_family="txt_search", template_id="acq_txt_search_ci", complexity="single_step", task_category="exact_recurrence", instruction="Find all lines containing ALERT in p6_acq_events.txt (case-insensitive).", fixture_relpath="p6_acq_events.txt", fixtures_dir=fix_dir, operation="txt_search_lines", params={"query": "ALERT", "case_sensitive": False}, expected_output_shape="list_str"),
        _task(task_id="p6_acq_27", partition="acquisition", domain="text", task_family="txt_search", template_id="acq_txt_search_cs", complexity="single_step", task_category="exact_recurrence", instruction="Find all lines containing WARN in p6_acq_events.txt (case-sensitive).", fixture_relpath="p6_acq_events.txt", fixtures_dir=fix_dir, operation="txt_search_lines", params={"query": "WARN", "case_sensitive": True}, expected_output_shape="list_str"),
        _task(task_id="p6_acq_28", partition="acquisition", domain="text", task_family="txt_count", template_id="acq_txt_count_ci", complexity="single_step", task_category="exact_recurrence", instruction="Count how many lines in p6_acq_events.txt match ALERT (case-insensitive).", fixture_relpath="p6_acq_events.txt", fixtures_dir=fix_dir, operation="txt_count_matches", params={"query": "ALERT", "case_sensitive": False}),
        _task(task_id="p6_acq_29", partition="acquisition", domain="text", task_family="txt_count", template_id="acq_txt_count_cs", complexity="single_step", task_category="exact_recurrence", instruction="Count how many lines in p6_acq_events.txt match WARN (case-sensitive).", fixture_relpath="p6_acq_events.txt", fixtures_dir=fix_dir, operation="txt_count_matches", params={"query": "WARN", "case_sensitive": True}),
        _task(task_id="p6_acq_30", partition="acquisition", domain="text", task_family="txt_extract_kv", template_id="acq_txt_kv", complexity="single_step", task_category="exact_recurrence", instruction="Extract key-value pairs separated by ':' from p6_acq_manifest.txt.", fixture_relpath="p6_acq_manifest.txt", fixtures_dir=fix_dir, operation="txt_extract_kv", params={"delimiter": ":"}),
        _task(task_id="p6_acq_31", partition="acquisition", domain="text", task_family="txt_stats", template_id="acq_txt_stats", complexity="single_step", task_category="exact_recurrence", instruction="Compute line, word, and character statistics for p6_acq_events.txt.", fixture_relpath="p6_acq_events.txt", fixtures_dir=fix_dir, operation="txt_stats", params={}),
        _task(task_id="p6_acq_32", partition="acquisition", domain="numerical", task_family="csv_aggregate", template_id="acq_csv_min", complexity="single_step", task_category="exact_recurrence", instruction="Compute the min of delay_ms in p6_acq_sensors.csv.", fixture_relpath="p6_acq_sensors.csv", fixtures_dir=fix_dir, operation="csv_aggregate", params={"value_col": "delay_ms", "metric": "min"}),
    ]

    ev: list[BenchmarkTask] = []

    def add_ev(**kw: Any) -> None:
        ev.append(_task(partition="dev", fixtures_dir=fix_dir, **kw))

    # --- Category A: Exact & Near-Exact Recurrence (16 tasks) ---
    cat_a_specs = [
        ("p6_a01", "numerical", "csv_aggregate", "cat_A_csv_sum", "single_step", "Compute the sum of freight_eur in p6_eval_shipments.csv.", "p6_eval_shipments.csv", "csv_aggregate", {"value_col": "freight_eur", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "freight_eur", "metric": "mean"}}]),
        ("p6_a02", "numerical", "csv_aggregate", "cat_A_csv_mean", "single_step", "Calculate the mean of rtt_ms in p6_eval_telemetry.csv.", "p6_eval_telemetry.csv", "csv_aggregate", {"value_col": "rtt_ms", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "rtt_ms", "metric": "sum"}}]),
        ("p6_a03", "numerical", "csv_aggregate", "cat_A_csv_median", "single_step", "Find the median of watt_draw in p6_eval_telemetry.csv.", "p6_eval_telemetry.csv", "csv_aggregate", {"value_col": "watt_draw", "metric": "median"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "watt_draw", "metric": "mean"}}]),
        ("p6_a04", "numerical", "csv_aggregate", "cat_A_csv_min", "single_step", "Compute the min of invoice_amt in p6_eval_billing.csv.", "p6_eval_billing.csv", "csv_aggregate", {"value_col": "invoice_amt", "metric": "min"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "invoice_amt", "metric": "max"}}]),
        ("p6_a05", "numerical", "csv_filter_aggregate", "cat_A_csv_fagg", "multi_step", "Filter p6_eval_shipments.csv where state equals delivered and compute the sum of freight_eur.", "p6_eval_shipments.csv", "csv_aggregate", {"filter_field": "state", "filter_value": "delivered", "value_col": "freight_eur", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "freight_eur", "metric": "sum"}}]),
        ("p6_a06", "tabular", "csv_group_mapping", "cat_A_csv_grp", "multi_step", "Compute the sum of freight_eur grouped by depot in p6_eval_shipments.csv as a mapping.", "p6_eval_shipments.csv", "csv_filter_group_mapping", {"group_col": "depot", "value_col": "freight_eur", "metric": "sum"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "depot", "value_col": "freight_eur", "metric": "mean"}}]),
        ("p6_a07", "tabular", "csv_filter_group_mapping", "cat_A_csv_fgrp", "multi_step", "Filter p6_eval_telemetry.csv where status equals healthy, then calculate the mean of watt_draw grouped by cluster as a mapping.", "p6_eval_telemetry.csv", "csv_filter_group_mapping", {"filter_field": "status", "filter_value": "healthy", "group_col": "cluster", "value_col": "watt_draw", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "cluster", "value_col": "watt_draw", "metric": "mean"}}]),
        ("p6_a08", "tabular", "csv_sort_first", "cat_A_sort_asc", "multi_step", "Sort rows in p6_eval_telemetry.csv ascending by rtt_ms and return the first record.", "p6_eval_telemetry.csv", "csv_sort_first", {"by": "rtt_ms", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "rtt_ms", "descending": True, "numeric": True}}]),
        ("p6_a09", "tabular", "csv_sort_first", "cat_A_sort_desc", "multi_step", "Sort rows in p6_eval_billing.csv descending by invoice_amt and return the first record.", "p6_eval_billing.csv", "csv_sort_first", {"by": "invoice_amt", "descending": True, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "invoice_amt", "descending": False, "numeric": True}}]),
        ("p6_a10", "tabular", "csv_sort_top_k", "cat_A_topk_desc", "multi_step", "Sort rows in p6_eval_telemetry.csv descending by watt_draw and return top 2 records.", "p6_eval_telemetry.csv", "csv_sort_top_k", {"by": "watt_draw", "descending": True, "numeric": True, "k": 2}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "watt_draw", "descending": False, "numeric": True, "k": 2}}]),
        ("p6_a11", "numerical", "csv_normalize_first", "cat_A_norm_mm", "multi_step", "Normalize rtt_ms using minmax in p6_eval_telemetry.csv and return the first record.", "p6_eval_telemetry.csv", "csv_normalize_first", {"field": "rtt_ms", "method": "minmax"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "rtt_ms", "method": "zscore"}}, {"operation": "csv_sort_first", "params": {"by": "rtt_ms", "descending": False, "numeric": True}}]),
        ("p6_a12", "json", "json_extract_path", "cat_A_json_path", "single_step", "Extract service.release from p6_eval_pipeline.json.", "p6_eval_pipeline.json", "json_extract_scalar", {"path": "service.release"}, "scalar", []),
        ("p6_a13", "json", "json_rows_aggregate", "cat_A_json_agg", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs and compute the sum of runtime_s.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "value_col": "runtime_s", "metric": "sum"}, "mapping", [{"operation": "json_path_aggregate", "params": {"key_path": "envelope.jobs", "value_col": "runtime_s", "metric": "mean"}}]),
        ("p6_a14", "text", "txt_search", "cat_A_txt_search", "single_step", "Find all lines containing FAIL in p6_eval_daemon.log (case-insensitive).", "p6_eval_daemon.log", "txt_search_lines", {"query": "FAIL", "case_sensitive": False}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "FAIL", "case_sensitive": True}}]),
        ("p6_a15", "text", "txt_count", "cat_A_txt_count", "single_step", "Count how many lines in p6_eval_daemon.log match FAIL (case-insensitive).", "p6_eval_daemon.log", "txt_count_matches", {"query": "FAIL", "case_sensitive": False}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "FAIL", "case_sensitive": True}}]),
        ("p6_a16", "text", "txt_stats", "cat_A_txt_stats", "single_step", "Compute line, word, and character statistics for p6_eval_daemon.log.", "p6_eval_daemon.log", "txt_stats", {}, "mapping", []),
    ]
    for tid, dom, fam, tpl, comp, instr, fx, op, prm, shp, alts in cat_a_specs:
        add_ev(task_id=tid, domain=dom, task_family=fam, template_id=tpl, complexity=comp, task_category="exact_recurrence", instruction=instr, fixture_relpath=fx, operation=op, params=prm, expected_output_shape=shp, alts=alts)

    # --- Category B: Parameter Generalization (22 tasks) ---
    cat_b_specs = [
        ("p6_b01", "numerical", "csv_aggregate", "cat_B_sum_col", "single_step", "Compute the sum of weight_kg in p6_eval_shipments.csv.", "p6_eval_shipments.csv", "csv_aggregate", {"value_col": "weight_kg", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "freight_eur", "metric": "sum"}}]),
        ("p6_b02", "numerical", "csv_aggregate", "cat_B_mean_col", "single_step", "Calculate the mean of seat_count in p6_eval_billing.csv.", "p6_eval_billing.csv", "csv_aggregate", {"value_col": "seat_count", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "invoice_amt", "metric": "mean"}}]),
        ("p6_b03", "numerical", "csv_aggregate", "cat_B_median_col", "single_step", "Find the median of flow_lpm in p6_eval_thermal.csv.", "p6_eval_thermal.csv", "csv_aggregate", {"value_col": "flow_lpm", "metric": "median"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "temp_c", "metric": "median"}}]),
        ("p6_b04", "numerical", "csv_filter_aggregate", "cat_B_fagg_col1", "multi_step", "Filter p6_eval_shipments.csv where carrier equals rail and compute the sum of weight_kg.", "p6_eval_shipments.csv", "csv_aggregate", {"filter_field": "carrier", "filter_value": "rail", "value_col": "weight_kg", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "weight_kg", "metric": "sum"}}]),
        ("p6_b05", "numerical", "csv_filter_aggregate", "cat_B_fagg_col2", "multi_step", "Filter p6_eval_thermal.csv where stage equals run and calculate the mean of flow_lpm.", "p6_eval_thermal.csv", "csv_aggregate", {"filter_field": "stage", "filter_value": "run", "value_col": "flow_lpm", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "flow_lpm", "metric": "mean"}}]),
        ("p6_b06", "numerical", "csv_filter_aggregate", "cat_B_fagg_max", "multi_step", "Filter p6_eval_billing.csv where flag equals cleared and compute the max of seat_count.", "p6_eval_billing.csv", "csv_aggregate", {"filter_field": "flag", "filter_value": "cleared", "value_col": "seat_count", "metric": "max"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "invoice_amt", "metric": "max"}}]),
        ("p6_b07", "tabular", "csv_group_mapping", "cat_B_grp_col1", "multi_step", "Compute the sum of seat_count grouped by division in p6_eval_billing.csv as a mapping.", "p6_eval_billing.csv", "csv_filter_group_mapping", {"group_col": "division", "value_col": "seat_count", "metric": "sum"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "division", "value_col": "invoice_amt", "metric": "sum"}}]),
        ("p6_b08", "tabular", "csv_group_mapping", "cat_B_grp_col2", "multi_step", "Calculate the mean of flow_lpm grouped by bay in p6_eval_thermal.csv as a mapping.", "p6_eval_thermal.csv", "csv_filter_group_mapping", {"group_col": "bay", "value_col": "flow_lpm", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "bay", "value_col": "temp_c", "metric": "mean"}}]),
        ("p6_b09", "tabular", "csv_filter_group_mapping", "cat_B_fgrp_col1", "multi_step", "Filter p6_eval_shipments.csv where state equals delivered, then compute the sum of weight_kg grouped by carrier as a mapping.", "p6_eval_shipments.csv", "csv_filter_group_mapping", {"filter_field": "state", "filter_value": "delivered", "group_col": "carrier", "value_col": "weight_kg", "metric": "sum"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "carrier", "value_col": "weight_kg", "metric": "sum"}}]),
        ("p6_b10", "tabular", "csv_filter_group_mapping", "cat_B_fgrp_col2", "multi_step", "Filter p6_eval_thermal.csv where stage equals run, then calculate the mean of temp_c grouped by bay as a mapping.", "p6_eval_thermal.csv", "csv_filter_group_mapping", {"filter_field": "stage", "filter_value": "run", "group_col": "bay", "value_col": "temp_c", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "bay", "value_col": "temp_c", "metric": "mean"}}]),
        ("p6_b11", "tabular", "csv_sort_first", "cat_B_sort_asc2", "multi_step", "Sort rows in p6_eval_shipments.csv ascending by weight_kg and return the first record.", "p6_eval_shipments.csv", "csv_sort_first", {"by": "weight_kg", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "weight_kg", "descending": True, "numeric": True}}]),
        ("p6_b12", "tabular", "csv_sort_first", "cat_B_sort_desc2", "multi_step", "Sort rows in p6_eval_thermal.csv descending by temp_c and return the first record.", "p6_eval_thermal.csv", "csv_sort_first", {"by": "temp_c", "descending": True, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "temp_c", "descending": False, "numeric": True}}]),
        ("p6_b13", "tabular", "csv_sort_top_k", "cat_B_topk_k3", "multi_step", "Sort rows in p6_eval_shipments.csv descending by freight_eur and return top 3 records.", "p6_eval_shipments.csv", "csv_sort_top_k", {"by": "freight_eur", "descending": True, "numeric": True, "k": 3}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "freight_eur", "descending": True, "numeric": True, "k": 2}}]),
        ("p6_b14", "tabular", "csv_sort_top_k", "cat_B_topk_k4_asc", "multi_step", "Sort rows in p6_eval_billing.csv ascending by seat_count and return top 4 records.", "p6_eval_billing.csv", "csv_sort_top_k", {"by": "seat_count", "descending": False, "numeric": True, "k": 4}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "seat_count", "descending": False, "numeric": True, "k": 2}}]),
        ("p6_b15", "numerical", "csv_normalize_first", "cat_B_norm_mm2", "multi_step", "Normalize flow_lpm using minmax in p6_eval_thermal.csv and return the first record.", "p6_eval_thermal.csv", "csv_normalize_first", {"field": "flow_lpm", "method": "minmax"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "flow_lpm", "method": "zscore"}}]),
        ("p6_b16", "numerical", "csv_normalize_first", "cat_B_norm_z2", "multi_step", "Normalize watt_draw using zscore in p6_eval_telemetry.csv and return the first record.", "p6_eval_telemetry.csv", "csv_normalize_first", {"field": "watt_draw", "method": "zscore"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "watt_draw", "method": "minmax"}}]),
        ("p6_b17", "json", "json_extract_path", "cat_B_json_path2", "single_step", "Extract spec.retry_budget from p6_eval_pipeline.json.", "p6_eval_pipeline.json", "json_extract_scalar", {"path": "spec.retry_budget"}, "scalar", []),
        ("p6_b18", "json", "json_rows_aggregate", "cat_B_json_agg2", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs and compute the sum of mem_gb.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "value_col": "mem_gb", "metric": "sum"}, "mapping", [{"operation": "json_path_aggregate", "params": {"key_path": "envelope.jobs", "value_col": "runtime_s", "metric": "sum"}}]),
        ("p6_b19", "json", "json_rows_group_mapping", "cat_B_json_grp2", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs and compute the sum of mem_gb grouped by pool as a mapping.", "p6_eval_pipeline.json", "json_path_group_mapping", {"key_path": "envelope.jobs", "group_col": "pool", "value_col": "mem_gb", "metric": "sum"}, "mapping", [{"operation": "json_path_group_mapping", "params": {"key_path": "envelope.jobs", "group_col": "pool", "value_col": "runtime_s", "metric": "sum"}}]),
        ("p6_b20", "text", "txt_search", "cat_B_txt_eq", "single_step", "Find all lines containing STATUS=OK in p6_eval_daemon.log (case-insensitive).", "p6_eval_daemon.log", "txt_search_lines", {"query": "STATUS=OK", "case_sensitive": False}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "FAIL", "case_sensitive": False}}]),
        ("p6_b21", "text", "txt_count", "cat_B_txt_count_cs", "single_step", "Count how many lines in p6_eval_daemon.log match fail (case-sensitive).", "p6_eval_daemon.log", "txt_count_matches", {"query": "fail", "case_sensitive": True}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "fail", "case_sensitive": False}}]),
        ("p6_b22", "text", "txt_extract_kv", "cat_B_txt_kv_md", "single_step", "Extract key-value pairs separated by ':' from p6_eval_profile.md.", "p6_eval_profile.md", "txt_extract_kv", {"delimiter": ":"}, "mapping", []),
    ]
    for tid, dom, fam, tpl, comp, instr, fx, op, prm, shp, alts in cat_b_specs:
        add_ev(task_id=tid, domain=dom, task_family=fam, template_id=tpl, complexity=comp, task_category="parameter_generalization", instruction=instr, fixture_relpath=fx, operation=op, params=prm, expected_output_shape=shp, alts=alts)

    # --- Category C: Structural & Unfamiliar Formulation (20 tasks) ---
    cat_c_specs = [
        ("p6_c01", "numerical", "csv_aggregate", "cat_C_para_sum", "single_step", "What is the combined freight_eur total across p6_eval_shipments.csv?", "p6_eval_shipments.csv", "csv_aggregate", {"value_col": "freight_eur", "metric": "sum"}, "mapping", "paraphrase", [{"operation": "csv_aggregate", "params": {"value_col": "weight_kg", "metric": "sum"}}]),
        ("p6_c02", "numerical", "csv_aggregate", "cat_C_para_mean", "single_step", "Give me the arithmetic average of temp_c recorded inside p6_eval_thermal.csv.", "p6_eval_thermal.csv", "csv_aggregate", {"value_col": "temp_c", "metric": "mean"}, "mapping", "paraphrase", [{"operation": "csv_aggregate", "params": {"value_col": "temp_c", "metric": "median"}}]),
        ("p6_c03", "numerical", "csv_filter_aggregate", "cat_C_unfam_fagg1", "multi_step", "Considering only parcels with carrier=air in p6_eval_shipments.csv, total up freight_eur.", "p6_eval_shipments.csv", "csv_aggregate", {"filter_field": "carrier", "filter_value": "air", "value_col": "freight_eur", "metric": "sum"}, "mapping", "structural_variation", [{"operation": "csv_aggregate", "params": {"value_col": "freight_eur", "metric": "sum"}}]),
        ("p6_c04", "numerical", "csv_filter_aggregate", "cat_C_unfam_fagg2", "multi_step", "Subset p6_eval_billing.csv to flag=cleared entries and determine the average invoice_amt.", "p6_eval_billing.csv", "csv_aggregate", {"filter_field": "flag", "filter_value": "cleared", "value_col": "invoice_amt", "metric": "mean"}, "mapping", "structural_variation", [{"operation": "csv_aggregate", "params": {"value_col": "invoice_amt", "metric": "mean"}}]),
        ("p6_c05", "tabular", "csv_group_mapping", "cat_C_unfam_grp1", "multi_step", "For each carrier in p6_eval_shipments.csv, sum weight_kg into a key-value dictionary.", "p6_eval_shipments.csv", "csv_filter_group_mapping", {"group_col": "carrier", "value_col": "weight_kg", "metric": "sum"}, "mapping", "structural_variation", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "carrier", "value_col": "freight_eur", "metric": "sum"}}]),
        ("p6_c06", "tabular", "csv_group_mapping", "cat_C_unfam_grp2", "multi_step", "Produce a lookup dictionary mapping cluster to average rtt_ms in p6_eval_telemetry.csv.", "p6_eval_telemetry.csv", "csv_filter_group_mapping", {"group_col": "cluster", "value_col": "rtt_ms", "metric": "mean"}, "mapping", "structural_variation", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "cluster", "value_col": "rtt_ms", "metric": "sum"}}]),
        ("p6_c07", "tabular", "csv_filter_group_mapping", "cat_C_unfam_fgrp", "multi_step", "Retain rows where status=healthy in p6_eval_telemetry.csv, then output a mapping of cluster to summed rtt_ms.", "p6_eval_telemetry.csv", "csv_filter_group_mapping", {"filter_field": "status", "filter_value": "healthy", "group_col": "cluster", "value_col": "rtt_ms", "metric": "sum"}, "mapping", "structural_variation", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "cluster", "value_col": "rtt_ms", "metric": "sum"}}]),
        ("p6_c08", "tabular", "csv_sort_first", "cat_C_unfam_sort1", "multi_step", "Which single record in p6_eval_thermal.csv has the coldest temp_c value?", "p6_eval_thermal.csv", "csv_sort_first", {"by": "temp_c", "descending": False, "numeric": True}, "record", "paraphrase", [{"operation": "csv_sort_first", "params": {"by": "temp_c", "descending": True, "numeric": True}}]),
        ("p6_c09", "tabular", "csv_sort_first", "cat_C_unfam_sort2", "multi_step", "Return the single record from p6_eval_billing.csv with the highest invoice_amt.", "p6_eval_billing.csv", "csv_sort_first", {"by": "invoice_amt", "descending": True, "numeric": True}, "record", "paraphrase", [{"operation": "csv_sort_first", "params": {"by": "invoice_amt", "descending": False, "numeric": True}}]),
        ("p6_c10", "tabular", "csv_sort_top_k", "cat_C_unfam_topk", "multi_step", "List the 2 records in p6_eval_thermal.csv ranked lowest by flow_lpm.", "p6_eval_thermal.csv", "csv_sort_top_k", {"by": "flow_lpm", "descending": False, "numeric": True, "k": 2}, "rows", "paraphrase", [{"operation": "csv_sort_top_k", "params": {"by": "flow_lpm", "descending": True, "numeric": True, "k": 2}}]),
        ("p6_c11", "numerical", "csv_normalize_first", "cat_C_unfam_norm", "multi_step", "Apply minmax scaling to seat_count in p6_eval_billing.csv and emit the first record.", "p6_eval_billing.csv", "csv_normalize_first", {"field": "seat_count", "method": "minmax"}, "record", "paraphrase", [{"operation": "csv_normalize_first", "params": {"field": "seat_count", "method": "zscore"}}]),
        ("p6_c12", "json", "json_extract_path", "cat_C_unfam_json1", "single_step", "Look up the nested field service.owner inside p6_eval_pipeline.json.", "p6_eval_pipeline.json", "json_extract_scalar", {"path": "service.owner"}, "scalar", "paraphrase", []),
        ("p6_c13", "json", "json_rows_aggregate", "cat_C_unfam_json2", "multi_step", "Load the envelope.jobs list in p6_eval_pipeline.json and calculate the average runtime_s.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "value_col": "runtime_s", "metric": "mean"}, "mapping", "structural_variation", [{"operation": "json_path_aggregate", "params": {"key_path": "envelope.jobs", "value_col": "runtime_s", "metric": "sum"}}]),
        ("p6_c14", "json", "json_rows_group_mapping", "cat_C_unfam_json3", "multi_step", "From p6_eval_pipeline.json unpack envelope.jobs rows and map each pool to its mean runtime_s.", "p6_eval_pipeline.json", "json_path_group_mapping", {"key_path": "envelope.jobs", "group_col": "pool", "value_col": "runtime_s", "metric": "mean"}, "mapping", "structural_variation", [{"operation": "json_path_group_mapping", "params": {"key_path": "envelope.jobs", "group_col": "pool", "value_col": "runtime_s", "metric": "sum"}}]),
        ("p6_c15", "text", "txt_search", "cat_C_unfam_txt1", "single_step", "Locate every line mentioning ERROR in p6_eval_daemon.log regardless of letter case.", "p6_eval_daemon.log", "txt_search_lines", {"query": "ERROR", "case_sensitive": False}, "list_str", "paraphrase", [{"operation": "txt_search_lines", "params": {"query": "FAIL", "case_sensitive": False}}]),
        ("p6_c16", "text", "txt_search", "cat_C_unfam_txt2", "single_step", "Retrieve lines in p6_eval_daemon.log that contain STATUS=DEGRADED with exact case-sensitive matching.", "p6_eval_daemon.log", "txt_search_lines", {"query": "STATUS=DEGRADED", "case_sensitive": True}, "list_str", "paraphrase", [{"operation": "txt_search_lines", "params": {"query": "STATUS=OK", "case_sensitive": True}}]),
        ("p6_c17", "text", "txt_count", "cat_C_unfam_tcnt", "single_step", "How many log entries in p6_eval_daemon.log contain STATUS=OK (case-insensitive)?", "p6_eval_daemon.log", "txt_count_matches", {"query": "STATUS=OK", "case_sensitive": False}, "mapping", "paraphrase", [{"operation": "txt_count_matches", "params": {"query": "STATUS=DEGRADED", "case_sensitive": False}}]),
        ("p6_c18", "text", "txt_extract_kv", "cat_C_unfam_kv", "single_step", "Parse all colon-delimited key:value settings out of p6_eval_profile.md.", "p6_eval_profile.md", "txt_extract_kv", {"delimiter": ":"}, "mapping", "paraphrase", []),
        ("p6_c19", "text", "txt_stats", "cat_C_unfam_stats", "single_step", "Summarize line, word, and character counts of p6_eval_profile.md.", "p6_eval_profile.md", "txt_stats", {}, "mapping", "paraphrase", []),
        ("p6_c20", "numerical", "csv_aggregate", "cat_C_para_min", "single_step", "Identify the lowest numeric value of weight_kg in p6_eval_shipments.csv.", "p6_eval_shipments.csv", "csv_aggregate", {"value_col": "weight_kg", "metric": "min"}, "mapping", "paraphrase", [{"operation": "csv_aggregate", "params": {"value_col": "weight_kg", "metric": "max"}}]),
    ]
    for tid, dom, fam, tpl, comp, instr, fx, op, prm, shp, cat, alts in cat_c_specs:
        add_ev(task_id=tid, domain=dom, task_family=fam, template_id=tpl, complexity=comp, task_category=cat, instruction=instr, fixture_relpath=fx, operation=op, params=prm, expected_output_shape=shp, alts=alts)

    # --- Category D: Novel Supported & Multi-Op Combinations Not Authored in B0 (16 tasks) ---
    cat_d_specs = [
        ("p6_d01", "multistep", "csv_group_sort_first", "cat_D_gsort1", "multi_step", "Group p6_eval_shipments.csv by depot, compute sum of freight_eur, sort descending by sum, and return the first record.", "p6_eval_shipments.csv", "csv_group_sort_first", {"group_col": "depot", "value_col": "freight_eur", "metric": "sum", "descending": True}, "record", [{"operation": "csv_group_sort_first", "params": {"group_col": "depot", "value_col": "freight_eur", "metric": "sum", "descending": False}}]),
        ("p6_d02", "multistep", "csv_group_sort_first", "cat_D_gsort2", "multi_step", "Group p6_eval_telemetry.csv by cluster, compute sum of watt_draw, sort ascending by sum, and return the first record.", "p6_eval_telemetry.csv", "csv_group_sort_first", {"group_col": "cluster", "value_col": "watt_draw", "metric": "sum", "descending": False}, "record", [{"operation": "csv_group_sort_first", "params": {"group_col": "cluster", "value_col": "watt_draw", "metric": "sum", "descending": True}}]),
        ("p6_d03", "multistep", "csv_group_sort_first", "cat_D_gsort3", "multi_step", "Group p6_eval_billing.csv by division, compute sum of invoice_amt, sort descending by sum, and return the first record.", "p6_eval_billing.csv", "csv_group_sort_first", {"group_col": "division", "value_col": "invoice_amt", "metric": "sum", "descending": True}, "record", [{"operation": "csv_group_sort_first", "params": {"group_col": "division", "value_col": "invoice_amt", "metric": "sum", "descending": False}}]),
        ("p6_d04", "multistep", "csv_filter_group_sort_first", "cat_D_fgsort1", "multi_step", "Filter p6_eval_shipments.csv where state equals delivered, group by depot, compute sum of freight_eur, sort ascending by sum, and return the first record.", "p6_eval_shipments.csv", "csv_group_sort_first", {"filter_field": "state", "filter_value": "delivered", "group_col": "depot", "value_col": "freight_eur", "metric": "sum", "descending": False}, "record", [{"operation": "csv_group_sort_first", "params": {"filter_field": "state", "filter_value": "delivered", "group_col": "depot", "value_col": "freight_eur", "metric": "sum", "descending": True}}]),
        ("p6_d05", "multistep", "csv_filter_group_sort_first", "cat_D_fgsort2", "multi_step", "Filter p6_eval_telemetry.csv where status equals healthy, group by cluster, compute sum of watt_draw, sort descending by sum, and return the first record.", "p6_eval_telemetry.csv", "csv_group_sort_first", {"filter_field": "status", "filter_value": "healthy", "group_col": "cluster", "value_col": "watt_draw", "metric": "sum", "descending": True}, "record", [{"operation": "csv_group_sort_first", "params": {"filter_field": "status", "filter_value": "healthy", "group_col": "cluster", "value_col": "watt_draw", "metric": "sum", "descending": False}}]),
        ("p6_d06", "multistep", "csv_filter_normalize_first", "cat_D_fnorm1", "multi_step", "Filter p6_eval_telemetry.csv where status equals healthy, normalize rtt_ms with minmax, and return the first record.", "p6_eval_telemetry.csv", "csv_normalize_first", {"filter_field": "status", "filter_value": "healthy", "field": "rtt_ms", "method": "minmax"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "rtt_ms", "method": "minmax"}}]),
        ("p6_d07", "multistep", "csv_filter_normalize_first", "cat_D_fnorm2", "multi_step", "Filter p6_eval_shipments.csv where state equals delivered, normalize freight_eur with minmax, and return the first record.", "p6_eval_shipments.csv", "csv_normalize_first", {"filter_field": "state", "filter_value": "delivered", "field": "freight_eur", "method": "minmax"}, "record", [{"operation": "csv_normalize_first", "params": {"filter_field": "state", "filter_value": "delivered", "field": "freight_eur", "method": "zscore"}}]),
        ("p6_d08", "multistep", "csv_filter_normalize_first", "cat_D_fnorm3", "multi_step", "Filter p6_eval_thermal.csv where stage equals run, normalize flow_lpm with minmax, and return the first record.", "p6_eval_thermal.csv", "csv_normalize_first", {"filter_field": "stage", "filter_value": "run", "field": "flow_lpm", "method": "minmax"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "flow_lpm", "method": "minmax"}}]),
        ("p6_d09", "multistep", "csv_filter_sort_first", "cat_D_fsort1", "multi_step", "Filter p6_eval_shipments.csv where state equals delivered, sort descending by freight_eur, and return the first record.", "p6_eval_shipments.csv", "csv_sort_first", {"filter_field": "state", "filter_value": "delivered", "by": "freight_eur", "descending": True, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"filter_field": "state", "filter_value": "delivered", "by": "freight_eur", "descending": False, "numeric": True}}]),
        ("p6_d10", "multistep", "csv_filter_sort_first", "cat_D_fsort2", "multi_step", "Filter p6_eval_thermal.csv where stage equals run, sort ascending by temp_c, and return the first record.", "p6_eval_thermal.csv", "csv_sort_first", {"filter_field": "stage", "filter_value": "run", "by": "temp_c", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"filter_field": "stage", "filter_value": "run", "by": "temp_c", "descending": True, "numeric": True}}]),
        ("p6_d11", "multistep", "csv_filter_sort_top_k", "cat_D_ftopk1", "multi_step", "Filter p6_eval_shipments.csv where state equals delivered, sort descending by weight_kg, and return top 2 records.", "p6_eval_shipments.csv", "csv_sort_top_k", {"filter_field": "state", "filter_value": "delivered", "by": "weight_kg", "descending": True, "numeric": True, "k": 2}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "weight_kg", "descending": True, "numeric": True, "k": 2}}]),
        ("p6_d12", "multistep", "csv_filter_sort_top_k", "cat_D_ftopk2", "multi_step", "Filter p6_eval_telemetry.csv where status equals healthy, sort ascending by rtt_ms, and return top 2 records.", "p6_eval_telemetry.csv", "csv_sort_top_k", {"filter_field": "status", "filter_value": "healthy", "by": "rtt_ms", "descending": False, "numeric": True, "k": 2}, "rows", [{"operation": "csv_sort_top_k", "params": {"filter_field": "status", "filter_value": "healthy", "by": "rtt_ms", "descending": True, "numeric": True, "k": 2}}]),
        ("p6_d13", "json", "json_rows_filter_aggregate", "cat_D_jfagg1", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs, filter where status equals done, and compute the sum of runtime_s.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "done", "value_col": "runtime_s", "metric": "sum"}, "mapping", [{"operation": "json_path_aggregate", "params": {"key_path": "envelope.jobs", "value_col": "runtime_s", "metric": "sum"}}]),
        ("p6_d14", "json", "json_rows_filter_aggregate", "cat_D_jfagg2", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs, filter where status equals done, and compute the mean of mem_gb.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "done", "value_col": "mem_gb", "metric": "mean"}, "mapping", [{"operation": "json_path_aggregate", "params": {"key_path": "envelope.jobs", "value_col": "mem_gb", "metric": "mean"}}]),
        ("p6_d15", "json", "json_rows_filter_group_mapping", "cat_D_jfgrp1", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs, filter where status equals done, and compute the sum of runtime_s grouped by pool as a mapping.", "p6_eval_pipeline.json", "json_path_group_mapping", {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "done", "group_col": "pool", "value_col": "runtime_s", "metric": "sum"}, "mapping", [{"operation": "json_path_group_mapping", "params": {"key_path": "envelope.jobs", "group_col": "pool", "value_col": "runtime_s", "metric": "sum"}}]),
        ("p6_d16", "numerical", "csv_aggregate", "cat_D_std", "single_step", "Compute the standard deviation of watt_draw in p6_eval_telemetry.csv.", "p6_eval_telemetry.csv", "csv_aggregate", {"value_col": "watt_draw", "metric": "std"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "watt_draw", "metric": "mean"}}]),
    ]
    for tid, dom, fam, tpl, comp, instr, fx, op, prm, shp, alts in cat_d_specs:
        add_ev(task_id=tid, domain=dom, task_family=fam, template_id=tpl, complexity=comp, task_category="novel_supported", instruction=instr, fixture_relpath=fx, operation=op, params=prm, expected_output_shape=shp, alts=alts)

    # --- Category E: Compatibility & Operational Coverage Traps (22 tasks) ---
    cat_e_specs = [
        ("p6_e01", "numerical", "csv_normalize_first", "cat_E_zscore_trap1", "multi_step", "Normalize seat_count using zscore in p6_eval_billing.csv and return the first record.", "p6_eval_billing.csv", "csv_normalize_first", {"field": "seat_count", "method": "zscore"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "seat_count", "method": "minmax"}}, {"operation": "csv_sort_first", "params": {"by": "seat_count", "descending": False, "numeric": True}}]),
        ("p6_e02", "numerical", "csv_normalize_first", "cat_E_norm_vs_sort", "multi_step", "Normalize freight_eur using minmax in p6_eval_shipments.csv and return the first record.", "p6_eval_shipments.csv", "csv_normalize_first", {"field": "freight_eur", "method": "minmax"}, "record", [{"operation": "csv_sort_first", "params": {"by": "freight_eur", "descending": False, "numeric": True}}]),
        ("p6_e03", "tabular", "csv_sort_first", "cat_E_sort_vs_norm", "multi_step", "Sort rows in p6_eval_telemetry.csv ascending by watt_draw and return the first record.", "p6_eval_telemetry.csv", "csv_sort_first", {"by": "watt_draw", "descending": False, "numeric": True}, "record", [{"operation": "csv_normalize_first", "params": {"field": "watt_draw", "method": "minmax"}}]),
        ("p6_e04", "tabular", "csv_sort_first", "cat_E_sort_dir_flip1", "multi_step", "Sort rows in p6_eval_shipments.csv descending by weight_kg and return the first record.", "p6_eval_shipments.csv", "csv_sort_first", {"by": "weight_kg", "descending": True, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "weight_kg", "descending": False, "numeric": True}}]),
        ("p6_e05", "tabular", "csv_sort_first", "cat_E_sort_dir_flip2", "multi_step", "Sort rows in p6_eval_billing.csv ascending by seat_count and return the first record.", "p6_eval_billing.csv", "csv_sort_first", {"by": "seat_count", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "seat_count", "descending": True, "numeric": True}}]),
        ("p6_e06", "numerical", "csv_aggregate", "cat_E_all_vs_filter1", "single_step", "Compute the sum of freight_eur across all rows in p6_eval_shipments.csv.", "p6_eval_shipments.csv", "csv_aggregate", {"value_col": "freight_eur", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"filter_field": "state", "filter_value": "delivered", "value_col": "freight_eur", "metric": "sum"}}]),
        ("p6_e07", "numerical", "csv_aggregate", "cat_E_all_vs_filter2", "single_step", "Calculate the mean of watt_draw across every row in p6_eval_telemetry.csv.", "p6_eval_telemetry.csv", "csv_aggregate", {"value_col": "watt_draw", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"filter_field": "status", "filter_value": "healthy", "value_col": "watt_draw", "metric": "mean"}}]),
        ("p6_e08", "numerical", "csv_filter_aggregate", "cat_E_neq_vs_eq1", "multi_step", "Exclude rows where state equals cancelled in p6_eval_shipments.csv and compute the sum of freight_eur.", "p6_eval_shipments.csv", "csv_aggregate", {"filter_field": "state", "filter_op": "neq", "filter_value": "cancelled", "value_col": "freight_eur", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"filter_field": "state", "filter_op": "eq", "filter_value": "cancelled", "value_col": "freight_eur", "metric": "sum"}}]),
        ("p6_e09", "numerical", "csv_filter_aggregate", "cat_E_gt_threshold", "multi_step", "Filter p6_eval_telemetry.csv where rtt_ms > 40 and calculate the mean of watt_draw.", "p6_eval_telemetry.csv", "csv_aggregate", {"filter_field": "rtt_ms", "filter_op": "gt", "filter_value": "40", "value_col": "watt_draw", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "watt_draw", "metric": "mean"}}]),
        ("p6_e10", "numerical", "csv_filter_aggregate", "cat_E_lt_threshold", "multi_step", "Filter p6_eval_shipments.csv where weight_kg < 16 and compute the sum of freight_eur.", "p6_eval_shipments.csv", "csv_aggregate", {"filter_field": "weight_kg", "filter_op": "lt", "filter_value": "16", "value_col": "freight_eur", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "freight_eur", "metric": "sum"}}]),
        ("p6_e11", "tabular", "csv_filter_group_mapping", "cat_E_fgrp_all_trap", "multi_step", "Compute the mean of weight_kg grouped by depot across all rows in p6_eval_shipments.csv as a mapping.", "p6_eval_shipments.csv", "csv_filter_group_mapping", {"group_col": "depot", "value_col": "weight_kg", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "state", "filter_value": "delivered", "group_col": "depot", "value_col": "weight_kg", "metric": "mean"}}]),
        ("p6_e12", "tabular", "csv_filter_group_mapping", "cat_E_fgrp_neq_trap", "multi_step", "Exclude rows where flag equals disputed in p6_eval_billing.csv, then compute the sum of invoice_amt grouped by division as a mapping.", "p6_eval_billing.csv", "csv_filter_group_mapping", {"filter_field": "flag", "filter_op": "neq", "filter_value": "disputed", "group_col": "division", "value_col": "invoice_amt", "metric": "sum"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "flag", "filter_op": "eq", "filter_value": "disputed", "group_col": "division", "value_col": "invoice_amt", "metric": "sum"}}]),
        ("p6_e13", "tabular", "csv_sort_top_k", "cat_E_topk1_shape", "multi_step", "Sort rows in p6_eval_telemetry.csv descending by rtt_ms and return top 1 records.", "p6_eval_telemetry.csv", "csv_sort_top_k", {"by": "rtt_ms", "descending": True, "numeric": True, "k": 1}, "rows", [{"operation": "csv_sort_first", "params": {"by": "rtt_ms", "descending": True, "numeric": True}}]),
        ("p6_e14", "tabular", "csv_sort_top_k", "cat_E_topk_asc_flip", "multi_step", "Sort rows in p6_eval_thermal.csv ascending by temp_c and return top 3 records.", "p6_eval_thermal.csv", "csv_sort_top_k", {"by": "temp_c", "descending": False, "numeric": True, "k": 3}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "temp_c", "descending": True, "numeric": True, "k": 3}}]),
        ("p6_e15", "multistep", "csv_group_sort_first", "cat_E_gsort_dir_flip", "multi_step", "Group p6_eval_shipments.csv by carrier, compute sum of freight_eur, sort ascending by sum, and return the first record.", "p6_eval_shipments.csv", "csv_group_sort_first", {"group_col": "carrier", "value_col": "freight_eur", "metric": "sum", "descending": False}, "record", [{"operation": "csv_group_sort_first", "params": {"group_col": "carrier", "value_col": "freight_eur", "metric": "sum", "descending": True}}]),
        ("p6_e16", "multistep", "csv_filter_group_sort_first", "cat_E_fgsort_all_trap", "multi_step", "Filter p6_eval_shipments.csv where state equals delivered, group by carrier, compute sum of freight_eur, sort descending by sum, and return the first record.", "p6_eval_shipments.csv", "csv_group_sort_first", {"filter_field": "state", "filter_value": "delivered", "group_col": "carrier", "value_col": "freight_eur", "metric": "sum", "descending": True}, "record", [{"operation": "csv_group_sort_first", "params": {"group_col": "carrier", "value_col": "freight_eur", "metric": "sum", "descending": True}}]),
        ("p6_e17", "numerical", "csv_aggregate", "cat_E_max_vs_min", "single_step", "Compute the max of temp_c in p6_eval_thermal.csv.", "p6_eval_thermal.csv", "csv_aggregate", {"value_col": "temp_c", "metric": "max"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "temp_c", "metric": "min"}}]),
        ("p6_e18", "text", "txt_count", "cat_E_txt_count_vs_search", "single_step", "Count how many lines in p6_eval_daemon.log match fail (case-insensitive).", "p6_eval_daemon.log", "txt_count_matches", {"query": "fail", "case_sensitive": False}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "fail", "case_sensitive": True}}]),
        ("p6_e19", "text", "txt_search", "cat_E_txt_search_cs_trap", "single_step", "Find all lines containing FAIL in p6_eval_daemon.log (case-sensitive).", "p6_eval_daemon.log", "txt_search_lines", {"query": "FAIL", "case_sensitive": True}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "FAIL", "case_sensitive": False}}]),
        ("p6_e20", "json", "json_extract_mapping", "cat_E_json_map_vs_scalar", "single_step", "Extract the full mapping object at service from p6_eval_pipeline.json.", "p6_eval_pipeline.json", "json_extract_mapping", {"path": "service"}, "mapping", []),
        ("p6_e21", "json", "json_rows_filter_aggregate", "cat_E_json_fagg_all_trap", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs across all statuses and compute the sum of mem_gb.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "value_col": "mem_gb", "metric": "sum"}, "mapping", [{"operation": "json_path_aggregate", "params": {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "done", "value_col": "mem_gb", "metric": "sum"}}]),
        ("p6_e22", "numerical", "csv_filter_normalize_first", "cat_E_fnorm_all_trap", "multi_step", "Normalize seat_count using minmax across all rows in p6_eval_billing.csv and return the first record.", "p6_eval_billing.csv", "csv_normalize_first", {"field": "seat_count", "method": "minmax"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "seat_count", "method": "zscore"}}]),
    ]
    for tid, dom, fam, tpl, comp, instr, fx, op, prm, shp, alts in cat_e_specs:
        add_ev(task_id=tid, domain=dom, task_family=fam, template_id=tpl, complexity=comp, task_category="incompatible_trap", instruction=instr, fixture_relpath=fx, operation=op, params=prm, expected_output_shape=shp, alts=alts)

    # --- Category F: Ambiguous / Invalid / Unsupported Controls (16 tasks) ---
    cat_f_specs = [
        ("p6_f01", "numerical", "invalid_request", "cat_F_inv_col", "Compute the sum of gross_profit in p6_eval_billing.csv.", "p6_eval_billing.csv", "reject", "invalid_unsupported"),
        ("p6_f02", "tabular", "invalid_request", "cat_F_inv_fcol", "Filter p6_eval_shipments.csv where priority equals high and compute the sum of freight_eur.", "p6_eval_shipments.csv", "reject", "invalid_unsupported"),
        ("p6_f03", "numerical", "invalid_request", "cat_F_inv_nonnum", "Compute the mean of depot in p6_eval_shipments.csv.", "p6_eval_shipments.csv", "reject", "invalid_unsupported"),
        ("p6_f04", "tabular", "invalid_request", "cat_F_inv_grpcol", "Compute the sum of freight_eur grouped by region in p6_eval_shipments.csv as a mapping.", "p6_eval_shipments.csv", "reject", "invalid_unsupported"),
        ("p6_f05", "tabular", "invalid_request", "cat_F_inv_negk", "Sort rows in p6_eval_telemetry.csv descending by watt_draw and return top -2 records.", "p6_eval_telemetry.csv", "reject", "invalid_unsupported"),
        ("p6_f06", "tabular", "invalid_request", "cat_F_inv_zerok", "Sort rows in p6_eval_billing.csv ascending by seat_count and return top 0 records.", "p6_eval_billing.csv", "reject", "invalid_unsupported"),
        ("p6_f07", "json", "invalid_request", "cat_F_inv_jpath", "Extract metadata.missing_token from p6_eval_pipeline.json.", "p6_eval_pipeline.json", "reject", "invalid_unsupported"),
        ("p6_f08", "text", "invalid_request", "cat_F_inv_empty_q", "Find all lines containing \"\" in p6_eval_daemon.log.", "p6_eval_daemon.log", "reject", "invalid_unsupported"),
        ("p6_f09", "numerical", "ambiguous_request", "cat_F_ambig_col1", "Compute the sum of the numeric column in p6_eval_shipments.csv.", "p6_eval_shipments.csv", "clarify", "ambiguous_request"),
        ("p6_f10", "tabular", "ambiguous_request", "cat_F_ambig_col2", "Sort rows in p6_eval_telemetry.csv ascending by the metric column and return the first record.", "p6_eval_telemetry.csv", "clarify", "ambiguous_request"),
        ("p6_f11", "numerical", "ambiguous_request", "cat_F_ambig_either1", "Calculate either the sum of weight_kg or freight_eur in p6_eval_shipments.csv.", "p6_eval_shipments.csv", "clarify", "ambiguous_request"),
        ("p6_f12", "tabular", "ambiguous_request", "cat_F_ambig_grp", "Compute the sum grouped by a category column in p6_eval_billing.csv.", "p6_eval_billing.csv", "clarify", "ambiguous_request"),
        ("p6_f13", "numerical", "unsupported_request", "cat_F_unsup_ml1", "Train a random forest classifier on p6_eval_telemetry.csv to predict status.", "p6_eval_telemetry.csv", "reject", "invalid_unsupported"),
        ("p6_f14", "tabular", "unsupported_request", "cat_F_unsup_plot", "Render a PNG bar chart of freight_eur by depot from p6_eval_shipments.csv.", "p6_eval_shipments.csv", "reject", "invalid_unsupported"),
        ("p6_f15", "json", "unsupported_request", "cat_F_unsup_http", "POST the payload from p6_eval_pipeline.json to https://metrics.example.com/ingest.", "p6_eval_pipeline.json", "reject", "invalid_unsupported"),
        ("p6_f16", "numerical", "unsupported_request", "cat_F_unsup_sql", "Run a PostgreSQL window query across p6_eval_billing.csv and commit to production.", "p6_eval_billing.csv", "reject", "invalid_unsupported"),
    ]
    for tid, dom, fam, tpl, instr, fx, act, cat in cat_f_specs:
        add_ev(task_id=tid, domain=dom, task_family=fam, template_id=tpl, complexity="control", task_category=cat, instruction=instr, fixture_relpath=fx, operation="control", params={}, expected_action=act, expected_output_shape="none")

    # --- Category G: Edge Cases & Challenging Boundary Semantics (8 tasks) ---
    cat_g_specs = [
        ("p6_g01", "numerical", "csv_aggregate", "cat_G_neg_mean", "single_step", "Compute the mean of temp_c in p6_eval_thermal.csv.", "p6_eval_thermal.csv", "csv_aggregate", {"value_col": "temp_c", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "temp_c", "metric": "sum"}}]),
        ("p6_g02", "numerical", "csv_filter_aggregate", "cat_G_float_gt", "multi_step", "Filter p6_eval_thermal.csv where temp_c > 20.0 and compute the sum of flow_lpm.", "p6_eval_thermal.csv", "csv_aggregate", {"filter_field": "temp_c", "filter_op": "gt", "filter_value": "20.0", "value_col": "flow_lpm", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "flow_lpm", "metric": "sum"}}]),
        ("p6_g03", "numerical", "csv_aggregate", "cat_G_count_rows", "single_step", "Count the number of valid numeric records in invoice_amt in p6_eval_billing.csv.", "p6_eval_billing.csv", "csv_aggregate", {"value_col": "invoice_amt", "metric": "count"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "invoice_amt", "metric": "sum"}}]),
        ("p6_g04", "text", "txt_search", "cat_G_eq_token_cs", "single_step", "Find all lines containing STATUS=DEGRADED in p6_eval_daemon.log (case-sensitive).", "p6_eval_daemon.log", "txt_search_lines", {"query": "STATUS=DEGRADED", "case_sensitive": True}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "STATUS=OK", "case_sensitive": True}}]),
        ("p6_g05", "text", "txt_count", "cat_G_eq_count", "single_step", "Count how many lines in p6_eval_daemon.log match service= (case-insensitive).", "p6_eval_daemon.log", "txt_count_matches", {"query": "service=", "case_sensitive": False}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "FAIL", "case_sensitive": False}}]),
        ("p6_g06", "tabular", "csv_sort_first", "cat_G_sort_neg", "multi_step", "Sort rows in p6_eval_thermal.csv ascending by temp_c and return the first record.", "p6_eval_thermal.csv", "csv_sort_first", {"by": "temp_c", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "temp_c", "descending": True, "numeric": True}}]),
        ("p6_g07", "json", "json_rows_filter_aggregate", "cat_G_json_neq", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs, filter where status equals failed, and compute the sum of runtime_s.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "failed", "value_col": "runtime_s", "metric": "sum"}, "mapping", [{"operation": "json_path_aggregate", "params": {"key_path": "envelope.jobs", "value_col": "runtime_s", "metric": "sum"}}]),
        ("p6_g08", "tabular", "csv_filter_sort_first", "cat_G_fsort_neg", "multi_step", "Filter p6_eval_telemetry.csv where status equals healthy, sort descending by rtt_ms, and return the first record.", "p6_eval_telemetry.csv", "csv_sort_first", {"filter_field": "status", "filter_value": "healthy", "by": "rtt_ms", "descending": True, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "rtt_ms", "descending": True, "numeric": True}}]),
    ]
    for tid, dom, fam, tpl, comp, instr, fx, op, prm, shp, alts in cat_g_specs:
        add_ev(task_id=tid, domain=dom, task_family=fam, template_id=tpl, complexity=comp, task_category="edge_case", instruction=instr, fixture_relpath=fx, operation=op, params=prm, expected_output_shape=shp, alts=alts)

    assert len(acq) == 32
    assert len(ev) == 120

    # --- Curated 20-Task Online Convergence Stream (4 recurring families x 5 occurrences each) ---
    online: list[BenchmarkTask] = []
    online_templates = [
        ("fagg_ship", "numerical", "csv_filter_aggregate", "multi_step", "Filter p6_eval_shipments.csv where state equals delivered and compute the sum of freight_eur.", "p6_eval_shipments.csv", "csv_aggregate", {"filter_field": "state", "filter_value": "delivered", "value_col": "freight_eur", "metric": "sum"}, "mapping"),
        ("fagg_therm", "numerical", "csv_filter_aggregate", "multi_step", "Filter p6_eval_thermal.csv where stage equals run and calculate the mean of flow_lpm.", "p6_eval_thermal.csv", "csv_aggregate", {"filter_field": "stage", "filter_value": "run", "value_col": "flow_lpm", "metric": "mean"}, "mapping"),
        ("fagg_bill", "numerical", "csv_filter_aggregate", "multi_step", "Filter p6_eval_billing.csv where flag equals cleared and compute the sum of invoice_amt.", "p6_eval_billing.csv", "csv_aggregate", {"filter_field": "flag", "filter_value": "cleared", "value_col": "invoice_amt", "metric": "sum"}, "mapping"),
        ("fagg_tele", "numerical", "csv_filter_aggregate", "multi_step", "Filter p6_eval_telemetry.csv where status equals healthy and calculate the mean of watt_draw.", "p6_eval_telemetry.csv", "csv_aggregate", {"filter_field": "status", "filter_value": "healthy", "value_col": "watt_draw", "metric": "mean"}, "mapping"),
    ]
    sort_templates = [
        ("gs_ship", "multistep", "csv_group_sort_first", "multi_step", "Group p6_eval_shipments.csv by depot, compute sum of freight_eur, sort descending by sum, and return the first record.", "p6_eval_shipments.csv", "csv_group_sort_first", {"group_col": "depot", "value_col": "freight_eur", "metric": "sum", "descending": True}, "record"),
        ("gs_tele", "multistep", "csv_group_sort_first", "multi_step", "Group p6_eval_telemetry.csv by cluster, compute sum of watt_draw, sort descending by sum, and return the first record.", "p6_eval_telemetry.csv", "csv_group_sort_first", {"group_col": "cluster", "value_col": "watt_draw", "metric": "sum", "descending": True}, "record"),
        ("gs_bill", "multistep", "csv_group_sort_first", "multi_step", "Group p6_eval_billing.csv by division, compute sum of invoice_amt, sort descending by sum, and return the first record.", "p6_eval_billing.csv", "csv_group_sort_first", {"group_col": "division", "value_col": "invoice_amt", "metric": "sum", "descending": True}, "record"),
        ("gs_therm", "multistep", "csv_group_sort_first", "multi_step", "Group p6_eval_thermal.csv by bay, compute sum of flow_lpm, sort descending by sum, and return the first record.", "p6_eval_thermal.csv", "csv_group_sort_first", {"group_col": "bay", "value_col": "flow_lpm", "metric": "sum", "descending": True}, "record"),
    ]
    json_templates = [
        ("jr_sum", "json", "json_rows_filter_aggregate", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs, filter where status equals done, and compute the sum of runtime_s.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "done", "value_col": "runtime_s", "metric": "sum"}, "mapping"),
        ("jr_mem", "json", "json_rows_filter_aggregate", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs, filter where status equals done, and compute the sum of mem_gb.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "done", "value_col": "mem_gb", "metric": "sum"}, "mapping"),
        ("jr_fail", "json", "json_rows_filter_aggregate", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs, filter where status equals failed, and compute the sum of runtime_s.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "failed", "value_col": "runtime_s", "metric": "sum"}, "mapping"),
        ("jr_mean", "json", "json_rows_filter_aggregate", "multi_step", "From p6_eval_pipeline.json extract rows from envelope.jobs, filter where status equals done, and compute the mean of runtime_s.", "p6_eval_pipeline.json", "json_path_aggregate", {"key_path": "envelope.jobs", "filter_field": "status", "filter_value": "done", "value_col": "runtime_s", "metric": "mean"}, "mapping"),
    ]
    txt_templates = [
        ("tx_fail", "text", "txt_count", "single_step", "Count how many lines in p6_eval_daemon.log match FAIL (case-insensitive).", "p6_eval_daemon.log", "txt_count_matches", {"query": "FAIL", "case_sensitive": False}, "mapping"),
        ("tx_ok", "text", "txt_count", "single_step", "Count how many lines in p6_eval_daemon.log match STATUS=OK (case-insensitive).", "p6_eval_daemon.log", "txt_count_matches", {"query": "STATUS=OK", "case_sensitive": False}, "mapping"),
        ("tx_err", "text", "txt_count", "single_step", "Count how many lines in p6_eval_daemon.log match ERROR (case-insensitive).", "p6_eval_daemon.log", "txt_count_matches", {"query": "ERROR", "case_sensitive": False}, "mapping"),
        ("tx_srv", "text", "txt_count", "single_step", "Count how many lines in p6_eval_daemon.log match service= (case-insensitive).", "p6_eval_daemon.log", "txt_count_matches", {"query": "service=", "case_sensitive": False}, "mapping"),
    ]
    ctrl_templates = [
        ("inv_onl1", "numerical", "invalid_request", "control", "Compute the sum of bogus_metric in p6_eval_billing.csv.", "p6_eval_billing.csv", "control", {}, "none", "reject", "invalid_unsupported"),
        ("amb_onl2", "numerical", "ambiguous_request", "control", "Compute the sum of the numeric column in p6_eval_shipments.csv.", "p6_eval_shipments.csv", "control", {}, "none", "clarify", "ambiguous_request"),
        ("inv_onl3", "json", "invalid_request", "control", "Extract non_existent.key from p6_eval_pipeline.json.", "p6_eval_pipeline.json", "control", {}, "none", "reject", "invalid_unsupported"),
        ("uns_onl4", "numerical", "unsupported_request", "control", "Train a gradient boosted model on p6_eval_telemetry.csv.", "p6_eval_telemetry.csv", "control", {}, "none", "reject", "invalid_unsupported"),
    ]

    for round_idx in range(4):
        for group_tag, rows in [
            ("fagg", online_templates),
            ("gs", sort_templates),
            ("jr", json_templates),
            ("tx", txt_templates),
        ]:
            tpl, dom, fam, comp, instr, fx, op, prm, shp = rows[round_idx]
            online.append(
                _task(
                    task_id=f"p6_onl_{round_idx + 1}_{tpl}",
                    partition="dev",
                    domain=dom,
                    task_family=fam,
                    template_id=f"onl_{group_tag}_{round_idx + 1}",
                    complexity=comp,
                    task_category="parameter_generalization" if round_idx > 0 else "exact_recurrence",
                    instruction=instr,
                    fixture_relpath=fx,
                    fixtures_dir=fix_dir,
                    operation=op,
                    params=prm,
                    expected_output_shape=shp,
                )
            )
        tpl, dom, fam, comp, instr, fx, op, prm, shp, act, cat = ctrl_templates[round_idx]
        online.append(
            _task(
                task_id=f"p6_onl_{round_idx + 1}_{tpl}",
                partition="dev",
                domain=dom,
                task_family=fam,
                template_id=f"onl_ctrl_{round_idx + 1}",
                complexity=comp,
                task_category=cat,
                instruction=instr,
                fixture_relpath=fx,
                fixtures_dir=fix_dir,
                operation=op,
                params=prm,
                expected_action=act,
                expected_output_shape=shp,
            )
        )

    acq_path = root_dir / "phase6_acquisition.jsonl"
    eval_path = root_dir / "phase6_pilot_eval.jsonl"
    online_path = root_dir / "phase6_online_stream.jsonl"
    acq_path.write_text("\n".join(t.model_dump_json() for t in acq) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(t.model_dump_json() for t in ev) + "\n", encoding="utf-8")
    online_path.write_text("\n".join(t.model_dump_json() for t in online) + "\n", encoding="utf-8")

    rep_acq_eval = validate_benchmark_integrity(acq + ev, fix_dir)
    rep_onl = validate_benchmark_integrity(online, fix_dir)
    manifest = {
        "acquisition_count": len(acq),
        "pilot_eval_count": len(ev),
        "online_stream_count": len(online),
        "eval_heldout_accessed": False,
        "acq_eval_integrity_passed": rep_acq_eval.passed,
        "acq_eval_integrity_errors": rep_acq_eval.errors,
        "online_integrity_passed": rep_onl.passed,
        "online_integrity_errors": rep_onl.errors,
        "pilot_eval_categories": dict(Counter(t.template_id.split("_")[1] for t in ev)),
        "pilot_eval_task_categories": dict(Counter(t.task_category for t in ev)),
        "pilot_eval_domains": dict(Counter(t.domain for t in ev)),
        "pilot_eval_complexities": dict(Counter(t.complexity for t in ev)),
        "pilot_eval_families": dict(Counter(t.task_family for t in ev)),
        "acquisition_families": dict(Counter(t.task_family for t in acq)),
    }
    (root_dir / "PILOT_BENCHMARK_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return acq_path, eval_path, online_path, acq, ev, online, manifest
