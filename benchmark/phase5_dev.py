"""Phase 5 development integration benchmark: acquisition + 36-task multi-baseline evaluation + 18-task online workload."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from benchmark.oracle import compute_reference_output
from benchmark.schema import BenchmarkTask, OracleSpec


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def create_phase5_dev_benchmark(
    root_dir: Path,
) -> tuple[Path, Path, Path, list[BenchmarkTask], list[BenchmarkTask], list[BenchmarkTask]]:
    """Materialize Phase 5 acquisition (10), dev eval (36), and online workload (18) partitions."""
    root_dir = root_dir.resolve()
    fix_dir = root_dir / "fixtures"
    fix_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint acquisition fixtures
    _write_csv(
        fix_dir / "p5_acq_ledger.csv",
        ["sku", "dept", "state", "units", "expense"],
        [
            {"sku": "L1", "dept": "eng", "state": "paid", "units": "4", "expense": "120.0"},
            {"sku": "L2", "dept": "eng", "state": "open", "units": "9", "expense": "300.0"},
            {"sku": "L3", "dept": "ops", "state": "paid", "units": "2", "expense": "80.0"},
            {"sku": "L4", "dept": "ops", "state": "paid", "units": "6", "expense": "160.0"},
            {"sku": "L5", "dept": "fin", "state": "paid", "units": "5", "expense": "210.0"},
        ],
    )
    _write_csv(
        fix_dir / "p5_acq_nodes.csv",
        ["node_id", "tier", "queue_ms", "load_score"],
        [
            {"node_id": "N1", "tier": "edge", "queue_ms": "42", "load_score": "0.65"},
            {"node_id": "N2", "tier": "core", "queue_ms": "15", "load_score": "0.25"},
            {"node_id": "N3", "tier": "core", "queue_ms": "78", "load_score": "0.90"},
            {"node_id": "N4", "tier": "edge", "queue_ms": "29", "load_score": "0.40"},
        ],
    )
    (fix_dir / "p5_acq_batch.json").write_text(
        json.dumps(
            {
                "service": {"name": "ingest", "ver": "2.1"},
                "jobs": [
                    {"job_id": "J1", "pool": "alpha", "duration_s": 14.0},
                    {"job_id": "J2", "pool": "alpha", "duration_s": 26.0},
                    {"job_id": "J3", "pool": "beta", "duration_s": 10.0},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (fix_dir / "p5_acq_syslog.txt").write_text(
        "CRITICAL: disk queue full\nINFO: boot complete\nCRITICAL: timeout on bus\nDEBUG: ok\n",
        encoding="utf-8",
    )

    # Disjoint Phase 5 evaluation fixtures (never identical to acquisition or Phase 2-4!)
    _write_csv(
        fix_dir / "p5_invoices.csv",
        ["inv", "region", "tier", "billable_hours", "total_usd"],
        [
            {"inv": "I1", "region": "north", "tier": "settled", "billable_hours": "10", "total_usd": "550.0"},
            {"inv": "I2", "region": "north", "tier": "pending", "billable_hours": "3", "total_usd": "120.0"},
            {"inv": "I3", "region": "south", "tier": "settled", "billable_hours": "8", "total_usd": "360.0"},
            {"inv": "I4", "region": "south", "tier": "settled", "billable_hours": "6", "total_usd": "240.0"},
            {"inv": "I5", "region": "west", "tier": "settled", "billable_hours": "14", "total_usd": "700.0"},
            {"inv": "I6", "region": "west", "tier": "void", "billable_hours": "2", "total_usd": "90.0"},
        ],
    )
    _write_csv(
        fix_dir / "p5_fleet.csv",
        ["host", "zone", "status", "ping_ms", "cpu_pct"],
        [
            {"host": "H1", "zone": "z1", "status": "active", "ping_ms": "61", "cpu_pct": "74.0"},
            {"host": "H2", "zone": "z1", "status": "idle", "ping_ms": "12", "cpu_pct": "11.0"},
            {"host": "H3", "zone": "z2", "status": "active", "ping_ms": "33", "cpu_pct": "48.0"},
            {"host": "H4", "zone": "z2", "status": "active", "ping_ms": "94", "cpu_pct": "92.0"},
            {"host": "H5", "zone": "z3", "status": "active", "ping_ms": "22", "cpu_pct": "27.0"},
        ],
    )
    (fix_dir / "p5_telemetry.json").write_text(
        json.dumps(
            {
                "cluster": {"name": "eu-central", "replicas": 5},
                "payload": {
                    "runs": [
                        {"id": "R1", "cluster_tag": "gpu-a", "cost_usd": 45.0},
                        {"id": "R2", "cluster_tag": "gpu-a", "cost_usd": 55.0},
                        {"id": "R3", "cluster_tag": "gpu-b", "cost_usd": 30.0},
                    ]
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (fix_dir / "p5_events.txt").write_text(
        "STATUS=OK module=auth\nALERT: high memory pressure\nSTATUS=OK module=cache\nALERT: socket reset\nTRACE: idle tick\n",
        encoding="utf-8",
    )
    (fix_dir / "p5_manifest.txt").write_text(
        "cluster: eu-west\nworkers: 12\nscheduler: deterministic\n",
        encoding="utf-8",
    )
    # Disjoint exact-recurrence dev fixtures (same schema & identical instructions; distinct data & SHA-256!)
    _write_csv(
        fix_dir / "p5_exact_ledger.csv",
        ["sku", "dept", "state", "units", "expense"],
        [
            {"sku": "LX1", "dept": "eng", "state": "paid", "units": "7", "expense": "310.0"},
            {"sku": "LX2", "dept": "ops", "state": "paid", "units": "3", "expense": "140.0"},
            {"sku": "LX3", "dept": "fin", "state": "open", "units": "8", "expense": "420.0"},
        ],
    )
    _write_csv(
        fix_dir / "p5_exact_nodes.csv",
        ["node_id", "tier", "queue_ms", "load_score"],
        [
            {"node_id": "NX1", "tier": "edge", "queue_ms": "51", "load_score": "0.70"},
            {"node_id": "NX2", "tier": "core", "queue_ms": "11", "load_score": "0.18"},
            {"node_id": "NX3", "tier": "core", "queue_ms": "84", "load_score": "0.95"},
        ],
    )
    (fix_dir / "p5_exact_syslog.txt").write_text(
        "CRITICAL: node nx3 unreachable\nINFO: healthcheck ok\nWARNING: high latency\n",
        encoding="utf-8",
    )

    acq_specs: list[tuple] = [
        ("p5_acq_csv_sum", "tabular", "csv_aggregate", "tpl_p5_a_sum", "novel_supported", "single_step", "Compute the sum of expense across all rows in the ledger CSV.", "p5_acq_ledger.csv", "csv_aggregate", {"value_col": "expense", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "expense", "metric": "mean"}}], "execute"),
        ("p5_acq_csv_fagg", "numerical", "csv_filter_aggregate", "tpl_p5_a_fagg", "novel_supported", "multi_step", "Filter p5_acq_ledger.csv where state equals paid and calculate the mean of expense.", "p5_acq_ledger.csv", "csv_aggregate", {"filter_field": "state", "filter_value": "paid", "value_col": "expense", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"filter_field": "state", "filter_value": "paid", "value_col": "expense", "metric": "sum"}}], "execute"),
        ("p5_acq_csv_grp", "numerical", "csv_group_mapping", "tpl_p5_a_grp", "novel_supported", "multi_step", "Compute sum of units grouped by dept in p5_acq_ledger.csv and return a mapping.", "p5_acq_ledger.csv", "csv_filter_group_mapping", {"group_col": "dept", "value_col": "units", "metric": "sum"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "dept", "value_col": "units", "metric": "mean"}}], "execute"),
        ("p5_acq_csv_fgrp", "numerical", "csv_filter_group_mapping", "tpl_p5_a_fgrp", "novel_supported", "multi_step", "Filter p5_acq_ledger.csv where state=paid, compute mean expense by dept, and return a mapping.", "p5_acq_ledger.csv", "csv_filter_group_mapping", {"filter_field": "state", "filter_value": "paid", "group_col": "dept", "value_col": "expense", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "state", "filter_value": "paid", "group_col": "dept", "value_col": "expense", "metric": "sum"}}], "execute"),
        ("p5_acq_csv_sort_asc", "tabular", "csv_sort_first", "tpl_p5_a_sasc", "novel_supported", "multi_step", "Sort the nodes CSV numerically by queue_ms ascending and return the first record.", "p5_acq_nodes.csv", "csv_sort_first", {"by": "queue_ms", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "queue_ms", "descending": True, "numeric": True}}], "execute"),
        ("p5_acq_csv_topk_desc", "tabular", "csv_sort_top_k", "tpl_p5_a_topk", "novel_supported", "multi_step", "Sort p5_acq_nodes.csv numerically by queue_ms descending and return the top 2 records.", "p5_acq_nodes.csv", "csv_sort_top_k", {"by": "queue_ms", "descending": True, "numeric": True, "k": 2}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "queue_ms", "descending": False, "numeric": True, "k": 2}}], "execute"),
        ("p5_acq_csv_norm", "numerical", "csv_normalize_first", "tpl_p5_a_norm", "novel_supported", "multi_step", "Normalize column queue_ms with minmax in p5_acq_nodes.csv and return the first record.", "p5_acq_nodes.csv", "csv_normalize_first", {"field": "queue_ms", "method": "minmax"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "queue_ms", "method": "zscore"}}], "execute"),
        ("p5_acq_json_path", "json", "json_extract_path", "tpl_p5_a_jpath", "novel_supported", "single_step", "Extract service.ver from p5_acq_batch.json.", "p5_acq_batch.json", "json_extract_scalar", {"path": "service.ver"}, "scalar", [{"operation": "json_extract_scalar", "params": {"path": "service.name"}}], "execute"),
        ("p5_acq_json_grp", "json", "json_rows_group_mapping", "tpl_p5_a_jgrp", "novel_supported", "multi_step", "Extract jobs from p5_acq_batch.json, compute sum of duration_s grouped by pool, and return a mapping.", "p5_acq_batch.json", "json_path_group_mapping", {"key_path": "jobs", "group_col": "pool", "value_col": "duration_s", "metric": "sum"}, "mapping", [{"operation": "json_path_group_mapping", "params": {"key_path": "jobs", "group_col": "pool", "value_col": "duration_s", "metric": "mean"}}], "execute"),
        ("p5_acq_txt_search", "text", "txt_search", "tpl_p5_a_tsearch", "novel_supported", "single_step", "Find all lines containing CRITICAL in the syslog text.", "p5_acq_syslog.txt", "txt_search_lines", {"query": "CRITICAL", "case_sensitive": False}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "INFO", "case_sensitive": False}}], "execute"),
    ]

    # 36 curated dev tasks across all required Phase 5 categories
    dev_specs: list[tuple] = [
        # --- Exact recurrence on disjoint files (3) ---
        ("p5_dev_exact_csv_sum", "tabular", "csv_aggregate", "tpl_p5_d_ex1", "exact_recurrence", "single_step", "Compute the sum of expense across all rows in the ledger CSV.", "p5_exact_ledger.csv", "csv_aggregate", {"value_col": "expense", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "expense", "metric": "mean"}}], "execute"),
        ("p5_dev_exact_sort_asc", "tabular", "csv_sort_first", "tpl_p5_d_ex2", "exact_recurrence", "multi_step", "Sort the nodes CSV numerically by queue_ms ascending and return the first record.", "p5_exact_nodes.csv", "csv_sort_first", {"by": "queue_ms", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "queue_ms", "descending": True, "numeric": True}}], "execute"),
        ("p5_dev_exact_txt_search", "text", "txt_search", "tpl_p5_d_ex3", "exact_recurrence", "single_step", "Find all lines containing CRITICAL in the syslog text.", "p5_exact_syslog.txt", "txt_search_lines", {"query": "CRITICAL", "case_sensitive": False}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "INFO", "case_sensitive": False}}], "execute"),

        # --- New artifacts & parameter variation (8) ---
        ("p5_dev_param_sum_hours", "tabular", "csv_aggregate", "tpl_p5_d_p1", "parameter_generalization", "single_step", "Compute the sum of billable_hours across all rows in p5_invoices.csv.", "p5_invoices.csv", "csv_aggregate", {"value_col": "billable_hours", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "total_usd", "metric": "sum"}}], "execute"),
        ("p5_dev_param_sum_usd", "tabular", "csv_aggregate", "tpl_p5_d_p2", "parameter_generalization", "single_step", "Compute the sum of total_usd across all rows in p5_invoices.csv.", "p5_invoices.csv", "csv_aggregate", {"value_col": "total_usd", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "billable_hours", "metric": "sum"}}], "execute"),
        ("p5_dev_param_fagg", "numerical", "csv_filter_aggregate", "tpl_p5_d_p3", "parameter_generalization", "multi_step", "Filter p5_invoices.csv where tier equals settled and calculate the mean of total_usd.", "p5_invoices.csv", "csv_aggregate", {"filter_field": "tier", "filter_value": "settled", "value_col": "total_usd", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "total_usd", "metric": "mean"}}], "execute"),
        ("p5_dev_param_grp", "numerical", "csv_group_mapping", "tpl_p5_d_p4", "parameter_generalization", "multi_step", "Compute sum of billable_hours grouped by region in p5_invoices.csv and return a mapping.", "p5_invoices.csv", "csv_filter_group_mapping", {"group_col": "region", "value_col": "billable_hours", "metric": "sum"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"group_col": "region", "value_col": "total_usd", "metric": "sum"}}], "execute"),
        ("p5_dev_param_fgrp", "numerical", "csv_filter_group_mapping", "tpl_p5_d_p5", "parameter_generalization", "multi_step", "Filter p5_invoices.csv where tier=settled, compute mean total_usd by region, and return a mapping.", "p5_invoices.csv", "csv_filter_group_mapping", {"filter_field": "tier", "filter_value": "settled", "group_col": "region", "value_col": "total_usd", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "tier", "filter_value": "settled", "group_col": "region", "value_col": "total_usd", "metric": "sum"}}], "execute"),
        ("p5_dev_param_sort_asc", "tabular", "csv_sort_first", "tpl_p5_d_p6", "parameter_generalization", "multi_step", "Sort p5_fleet.csv numerically by ping_ms ascending and return the first record.", "p5_fleet.csv", "csv_sort_first", {"by": "ping_ms", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "ping_ms", "descending": True, "numeric": True}}], "execute"),
        ("p5_dev_param_topk_3", "tabular", "csv_sort_top_k", "tpl_p5_d_p7", "parameter_generalization", "multi_step", "Sort p5_fleet.csv numerically by cpu_pct descending and return the top 3 records.", "p5_fleet.csv", "csv_sort_top_k", {"by": "cpu_pct", "descending": True, "numeric": True, "k": 3}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "cpu_pct", "descending": False, "numeric": True, "k": 3}}], "execute"),
        ("p5_dev_param_norm", "numerical", "csv_normalize_first", "tpl_p5_d_p8", "parameter_generalization", "multi_step", "Normalize column cpu_pct with minmax in p5_fleet.csv and return the first record.", "p5_fleet.csv", "csv_normalize_first", {"field": "cpu_pct", "method": "minmax"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "cpu_pct", "method": "zscore"}}], "execute"),

        # --- Instruction paraphrasing & unusual valid phrasing (5) ---
        ("p5_dev_para_sum", "tabular", "csv_aggregate", "tpl_p5_d_pr1", "paraphrase", "single_step", "Add up all ping_ms numbers over every entry in p5_fleet.csv.", "p5_fleet.csv", "csv_aggregate", {"value_col": "ping_ms", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "cpu_pct", "metric": "sum"}}], "execute"),
        ("p5_dev_para_txt_eq", "text", "txt_search", "tpl_p5_d_pr2", "paraphrase", "single_step", "Return all lines matching STATUS=OK inside p5_events.txt.", "p5_events.txt", "txt_search_lines", {"query": "STATUS=OK", "case_sensitive": False}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "ALERT", "case_sensitive": False}}], "execute"),
        ("p5_dev_para_json_path", "json", "json_extract_path", "tpl_p5_d_pr3", "paraphrase", "single_step", "Read nested field cluster.name out of p5_telemetry.json.", "p5_telemetry.json", "json_extract_scalar", {"path": "cluster.name"}, "scalar", [{"operation": "json_extract_scalar", "params": {"path": "cluster.replicas"}}], "execute"),
        ("p5_dev_para_sort_rank", "tabular", "csv_sort_first", "tpl_p5_d_pr4", "paraphrase", "multi_step", "Find the lowest cpu_pct row by ranking p5_fleet.csv numerically ascending.", "p5_fleet.csv", "csv_sort_first", {"by": "cpu_pct", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "cpu_pct", "descending": True, "numeric": True}}], "execute"),
        ("p5_dev_para_txt_alert", "text", "txt_search", "tpl_p5_d_pr5", "paraphrase", "single_step", "Locate lines containing ALERT in p5_events.txt.", "p5_events.txt", "txt_search_lines", {"query": "ALERT", "case_sensitive": False}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "TRACE", "case_sensitive": False}}], "execute"),

        # --- Structural variations (3) ---
        ("p5_dev_struct_json_nested", "json", "json_rows_group_mapping", "tpl_p5_d_st1", "structural_variation", "multi_step", "Extract payload.runs from p5_telemetry.json, compute sum of cost_usd grouped by cluster_tag, and return a mapping.", "p5_telemetry.json", "json_path_group_mapping", {"key_path": "payload.runs", "group_col": "cluster_tag", "value_col": "cost_usd", "metric": "sum"}, "mapping", [{"operation": "json_path_group_mapping", "params": {"key_path": "payload.runs", "group_col": "cluster_tag", "value_col": "cost_usd", "metric": "mean"}}], "execute"),
        ("p5_dev_struct_fleet_grp", "numerical", "csv_filter_group_mapping", "tpl_p5_d_st2", "structural_variation", "multi_step", "Keep status=active in p5_fleet.csv, compute mean ping_ms per zone, and return a mapping.", "p5_fleet.csv", "csv_filter_group_mapping", {"filter_field": "status", "filter_value": "active", "group_col": "zone", "value_col": "ping_ms", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "status", "filter_value": "active", "group_col": "zone", "value_col": "ping_ms", "metric": "sum"}}], "execute"),
        ("p5_dev_struct_topk_2", "tabular", "csv_sort_top_k", "tpl_p5_d_st3", "structural_variation", "multi_step", "Sort p5_invoices.csv numerically by total_usd descending and return the top 2 records.", "p5_invoices.csv", "csv_sort_top_k", {"by": "total_usd", "descending": True, "numeric": True, "k": 2}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "total_usd", "descending": False, "numeric": True, "k": 2}}], "execute"),

        # --- Novel supported operations not in acquisition (4) ---
        ("p5_dev_novel_txt_count", "text", "txt_count", "tpl_p5_d_n1", "novel_supported", "single_step", "How many lines mention ALERT in p5_events.txt?", "p5_events.txt", "txt_count_matches", {"query": "ALERT", "case_sensitive": False}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "TRACE", "case_sensitive": False}}], "execute"),
        ("p5_dev_novel_txt_stats", "text", "txt_stats", "tpl_p5_d_n2", "novel_supported", "single_step", "Compute line, word, and character counts for p5_events.txt.", "p5_events.txt", "txt_stats", {}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "ALERT", "case_sensitive": False}}], "execute"),
        ("p5_dev_novel_txt_kv", "text", "txt_extract_kv", "tpl_p5_d_n3", "novel_supported", "single_step", "Extract colon-delimited key-value pairs from p5_manifest.txt.", "p5_manifest.txt", "txt_extract_kv", {"delimiter": ":"}, "mapping", [], "execute"),
        ("p5_dev_novel_json_agg", "json", "json_rows_aggregate", "tpl_p5_d_n4", "novel_supported", "multi_step", "Extract payload.runs rows from p5_telemetry.json and compute the mean of cost_usd.", "p5_telemetry.json", "json_path_aggregate", {"key_path": "payload.runs", "value_col": "cost_usd", "metric": "mean"}, "mapping", [{"operation": "json_path_aggregate", "params": {"key_path": "payload.runs", "value_col": "cost_usd", "metric": "sum"}}], "execute"),

        # --- Semantically misleading / polarity traps / changed output shapes (6) ---
        ("p5_dev_trap_sort_desc", "tabular", "csv_sort_first", "tpl_p5_d_t1", "incompatible_trap", "multi_step", "Sort p5_fleet.csv numerically by ping_ms descending and return the first record.", "p5_fleet.csv", "csv_sort_first", {"by": "ping_ms", "descending": True, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "ping_ms", "descending": False, "numeric": True}}], "execute"),
        ("p5_dev_trap_mean_all", "tabular", "csv_aggregate", "tpl_p5_d_t2", "incompatible_trap", "single_step", "Compute the mean of total_usd across all rows in p5_invoices.csv.", "p5_invoices.csv", "csv_aggregate", {"value_col": "total_usd", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "total_usd", "metric": "sum"}}], "execute"),
        ("p5_dev_trap_fagg_neq", "numerical", "csv_filter_aggregate", "tpl_p5_d_t3", "incompatible_trap", "multi_step", "Exclude rows where tier != settled in p5_invoices.csv and calculate mean total_usd.", "p5_invoices.csv", "csv_aggregate", {"filter_field": "tier", "filter_op": "neq", "filter_value": "settled", "value_col": "total_usd", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"filter_field": "tier", "filter_op": "eq", "filter_value": "settled", "value_col": "total_usd", "metric": "mean"}}], "execute"),
        ("p5_dev_trap_fgrp_sum", "numerical", "csv_filter_group_mapping", "tpl_p5_d_t4", "incompatible_trap", "multi_step", "Filter p5_invoices.csv where tier=settled, sum total_usd by region, and return a mapping.", "p5_invoices.csv", "csv_filter_group_mapping", {"filter_field": "tier", "filter_value": "settled", "group_col": "region", "value_col": "total_usd", "metric": "sum"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "tier", "filter_value": "settled", "group_col": "region", "value_col": "total_usd", "metric": "mean"}}], "execute"),
        ("p5_dev_trap_norm_z", "numerical", "csv_normalize_first", "tpl_p5_d_t5", "incompatible_trap", "multi_step", "Normalize column cpu_pct with zscore in p5_fleet.csv and return the first record.", "p5_fleet.csv", "csv_normalize_first", {"field": "cpu_pct", "method": "zscore"}, "record", [{"operation": "csv_normalize_first", "params": {"field": "cpu_pct", "method": "minmax"}}], "execute"),
        ("p5_dev_trap_topk_1_shape", "tabular", "csv_sort_top_k", "tpl_p5_d_t6", "incompatible_trap", "multi_step", "Sort p5_fleet.csv numerically by ping_ms ascending and return the top 2 records.", "p5_fleet.csv", "csv_sort_top_k", {"by": "ping_ms", "descending": False, "numeric": True, "k": 2}, "rows", [{"operation": "csv_sort_top_k", "params": {"by": "ping_ms", "descending": True, "numeric": True, "k": 2}}], "execute"),

        # --- Invalid parameters (4) ---
        ("p5_dev_inv_col", "tabular", "invalid_request", "tpl_p5_d_i1", "invalid_unsupported", "control", "Compute the total profit_margin across all rows in p5_invoices.csv.", "p5_invoices.csv", "reject", {}, "none", [], "reject"),
        ("p5_dev_inv_grp_col", "tabular", "invalid_request", "tpl_p5_d_i2", "invalid_unsupported", "control", "Compute sum of total_usd grouped by territory in p5_invoices.csv and return a mapping.", "p5_invoices.csv", "reject", {}, "none", [], "reject"),
        ("p5_dev_inv_json_path", "json", "invalid_request", "tpl_p5_d_i3", "invalid_unsupported", "control", "Extract missing_section.token from p5_telemetry.json.", "p5_telemetry.json", "reject", {}, "none", [], "reject"),
        ("p5_dev_inv_neg_k", "tabular", "invalid_request", "tpl_p5_d_i4", "invalid_unsupported", "control", "Sort p5_fleet.csv numerically by ping_ms descending and return the top 0 records.", "p5_fleet.csv", "reject", {}, "none", [], "reject"),

        # --- Ambiguous & Unsupported controls (3) ---
        ("p5_dev_ambig_col", "tabular", "ambiguous_request", "tpl_p5_d_am1", "ambiguous_request", "control", "Compute the sum of the numeric column in p5_invoices.csv.", "p5_invoices.csv", "clarify", {}, "none", [], "clarify"),
        ("p5_dev_ambig_either", "tabular", "ambiguous_request", "tpl_p5_d_am2", "ambiguous_request", "control", "Calculate average of ping_ms or cpu_pct in p5_fleet.csv.", "p5_fleet.csv", "clarify", {}, "none", [], "clarify"),
        ("p5_dev_unsup_ml", "tabular", "unsupported_request", "tpl_p5_d_u1", "invalid_unsupported", "control", "Run linear regression predicting total_usd from billable_hours in p5_invoices.csv.", "p5_invoices.csv", "reject", {}, "none", [], "reject"),
    ]

    def _materialize(specs: list[tuple], partition: str, out_file: Path) -> list[BenchmarkTask]:
        tasks: list[BenchmarkTask] = []
        for row in specs:
            tid, dom, fam, tpl, cat, comp, inst, fix, op, params, shape, alts, exp_act = row
            if exp_act == "execute":
                exp_out = compute_reference_output(fix_dir / fix, op, params)
                oracle = OracleSpec(
                    operation=op,
                    params=params,
                    expected_action="execute",
                    expected_output=exp_out,
                    expected_output_shape=shape,
                    discriminative_alternatives=alts,
                )
            else:
                oracle = OracleSpec(
                    operation=exp_act,
                    params={},
                    expected_action=exp_act,
                    expected_output=None,
                    expected_output_shape="none",
                )
            tasks.append(
                BenchmarkTask(
                    task_id=tid,
                    partition=partition,  # type: ignore[arg-type]
                    domain=dom,
                    task_family=fam,
                    template_id=tpl,
                    complexity=comp,
                    task_category=cat,
                    instruction=inst,
                    fixture_relpath=fix,
                    oracle=oracle,
                )
            )
        with out_file.open("w", encoding="utf-8") as f:
            for t in tasks:
                f.write(t.model_dump_json() + "\n")
        return tasks

    acq_path = root_dir / "phase5_acquisition.jsonl"
    dev_path = root_dir / "phase5_dev_eval.jsonl"
    online_path = root_dir / "phase5_online_workload.jsonl"

    acq_tasks = _materialize(acq_specs, "acquisition", acq_path)
    dev_tasks = _materialize(dev_specs, "dev", dev_path)

    # 18-task online comparison subset (balanced repeated/generalized/trap/control subset)
    online_ids = {
        "p5_dev_param_sum_hours",
        "p5_dev_param_sum_usd",
        "p5_dev_param_fagg",
        "p5_dev_param_grp",
        "p5_dev_param_fgrp",
        "p5_dev_param_sort_asc",
        "p5_dev_param_topk_3",
        "p5_dev_param_norm",
        "p5_dev_para_sum",
        "p5_dev_para_txt_eq",
        "p5_dev_para_txt_alert",
        "p5_dev_struct_fleet_grp",
        "p5_dev_struct_topk_2",
        "p5_dev_trap_sort_desc",
        "p5_dev_trap_mean_all",
        "p5_dev_inv_col",
        "p5_dev_ambig_col",
        "p5_dev_unsup_ml",
    }
    online_tasks = [t for t in dev_tasks if t.task_id in online_ids]
    with online_path.open("w", encoding="utf-8") as f:
        for t in online_tasks:
            f.write(t.model_dump_json() + "\n")

    return acq_path, dev_path, online_path, acq_tasks, dev_tasks, online_tasks
