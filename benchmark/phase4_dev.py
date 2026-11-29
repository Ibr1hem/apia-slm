"""Phase 4 development-only acquisition and reuse benchmark (disjoint from qualification and held-out)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmark.oracle.independent_oracle import compute_reference_output
from benchmark.schema import BenchmarkTask, OracleSpec


def create_phase4_dev_benchmark(root_dir: Path) -> tuple[Path, Path, list[BenchmarkTask], list[BenchmarkTask]]:
    """Create separate acquisition (6 tasks) and reuse-dev (16 tasks) partitions."""
    fix_dir = root_dir / "fixtures"
    fix_dir.mkdir(parents=True, exist_ok=True)

    # Acquisition-only fixtures
    (fix_dir / "acq_ledger.csv").write_text(
        "dept,status,units,cost\n"
        "Alpha,completed,3,12.0\n"
        "Alpha,pending,5,40.0\n"
        "Beta,completed,7,28.0\n"
        "Beta,completed,9,36.0\n",
        encoding="utf-8",
    )
    (fix_dir / "acq_rank.csv").write_text(
        "item,rank_score,qty\n"
        "ItemA,15,2\n"
        "ItemB,4,10\n"
        "ItemC,22,7\n",
        encoding="utf-8",
    )
    (fix_dir / "acq_events.json").write_text(
        json.dumps(
            {
                "records": [
                    {"bucket": "fast", "dur_ms": 12.0},
                    {"bucket": "fast", "dur_ms": 18.0},
                    {"bucket": "slow", "dur_ms": 65.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    (fix_dir / "acq_notes.txt").write_text(
        "NOTICE: system online\nERROR: disk space warning\nERROR: retry succeeded\nINFO: idle check\n",
        encoding="utf-8",
    )

    # Disjoint dev-reuse fixtures (different files, columns, values, schemas)
    (fix_dir / "dev_billing.csv").write_text(
        "region,tier,status,hours,amount\n"
        "West,pro,completed,4,80.0\n"
        "West,free,cancelled,10,200.0\n"
        "East,pro,completed,6,120.0\n"
        "East,pro,completed,2,60.0\n"
        "Central,ent,completed,8,160.0\n",
        encoding="utf-8",
    )
    (fix_dir / "dev_devices.csv").write_text(
        "node,latency,watt\n"
        "N1,120,45\n"
        "N2,35,80\n"
        "N3,210,15\n"
        "N4,18,62\n",
        encoding="utf-8",
    )
    (fix_dir / "dev_jobs.json").write_text(
        json.dumps(
            {
                "payload": {
                    "jobs": [
                        {"queue": "gpu", "cost": 25.0},
                        {"queue": "gpu", "cost": 35.0},
                        {"queue": "cpu", "cost": 10.0},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (fix_dir / "dev_sys.txt").write_text(
        "BOOT: kernel ready\nWARN: cache cold\nTIMEOUT: worker 2 stalled\nWARN: retry triggered\nINFO: done\n",
        encoding="utf-8",
    )

    acq_specs: list[dict[str, Any]] = [
        ("p4_acq_csv_sum", "tabular", "csv_aggregate", "tpl_p4_sum", "novel_supported", "single_step", "Compute the total cost across all rows in acq_ledger.csv.", "acq_ledger.csv", "csv_aggregate", {"value_col": "cost", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "cost", "metric": "mean"}}], "execute"),
        ("p4_acq_csv_grp", "numerical", "csv_filter_group_mapping", "tpl_p4_fgrp", "novel_supported", "multi_step", "Filter acq_ledger.csv to status=completed, compute mean cost by dept, and return a dept->mean mapping.", "acq_ledger.csv", "csv_filter_group_mapping", {"filter_field": "status", "filter_value": "completed", "group_col": "dept", "value_col": "cost", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "status", "filter_value": "completed", "group_col": "dept", "value_col": "cost", "metric": "sum"}}], "execute"),
        ("p4_acq_csv_sort_asc", "tabular", "csv_sort_first", "tpl_p4_sort_asc", "novel_supported", "multi_step", "Sort acq_rank.csv numerically by rank_score ascending and return the first record.", "acq_rank.csv", "csv_sort_first", {"by": "rank_score", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "rank_score", "descending": True, "numeric": True}}], "execute"),
        ("p4_acq_json_grp", "json", "json_rows_group_mapping", "tpl_p4_jgrp", "novel_supported", "multi_step", "Extract records from acq_events.json, sum dur_ms by bucket, and return a mapping.", "acq_events.json", "json_path_group_mapping", {"key_path": "records", "group_col": "bucket", "value_col": "dur_ms", "metric": "sum"}, "mapping", [{"operation": "json_path_group_mapping", "params": {"key_path": "records", "group_col": "bucket", "value_col": "dur_ms", "metric": "mean"}}], "execute"),
        ("p4_acq_txt_search", "text", "txt_search", "tpl_p4_tsearch", "novel_supported", "single_step", "Find all lines containing ERROR in acq_notes.txt.", "acq_notes.txt", "txt_search_lines", {"query": "ERROR", "case_sensitive": False}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "NOTICE", "case_sensitive": False}}], "execute"),
        ("p4_acq_txt_count", "text", "txt_count", "tpl_p4_tcount", "novel_supported", "single_step", "Count how many lines in acq_notes.txt contain ERROR.", "acq_notes.txt", "txt_count_matches", {"query": "ERROR", "case_sensitive": False}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "INFO", "case_sensitive": False}}], "execute"),
    ]

    dev_specs: list[dict[str, Any]] = [
        # 1. Exact instruction recurrence (new file, new column? exact wording matches canonical or close)
        ("p4_dev_exact_sum", "tabular", "csv_aggregate", "tpl_p4_d_sum", "exact_recurrence", "single_step", "Compute the total amount across all rows in dev_billing.csv.", "dev_billing.csv", "csv_aggregate", {"value_col": "amount", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "amount", "metric": "mean"}}], "execute"),
        # 2. Parameter generalization: new file + new column (hours) + paraphrase
        ("p4_dev_param_sum_hours", "tabular", "csv_aggregate", "tpl_p4_d_sum_p", "parameter_generalization", "single_step", "Add up all hours values across every row in dev_billing.csv.", "dev_billing.csv", "csv_aggregate", {"value_col": "hours", "metric": "sum"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "hours", "metric": "mean"}}], "execute"),
        # 3. Parameter generalization: new file + new group_by (region) + new value (amount) + filter
        ("p4_dev_param_fgrp", "numerical", "csv_filter_group_mapping", "tpl_p4_d_fgrp", "parameter_generalization", "multi_step", "Keep status=completed in dev_billing.csv, calculate mean amount by region, and return a mapping.", "dev_billing.csv", "csv_filter_group_mapping", {"filter_field": "status", "filter_value": "completed", "group_col": "region", "value_col": "amount", "metric": "mean"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "status", "filter_value": "completed", "group_col": "region", "value_col": "amount", "metric": "sum"}}], "execute"),
        # 4. Parameter generalization: sort ascending on new file/column (latency)
        ("p4_dev_param_sort_asc", "tabular", "csv_sort_first", "tpl_p4_d_sasc", "parameter_generalization", "multi_step", "Sort dev_devices.csv numerically by latency ascending and return the first record.", "dev_devices.csv", "csv_sort_first", {"by": "latency", "descending": False, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "latency", "descending": True, "numeric": True}}], "execute"),
        # 5. Incompatible trap: opposite sort direction (descending vs acquired ascending!) -> MUST NOT reuse asc skill
        ("p4_dev_trap_sort_desc", "tabular", "csv_sort_first", "tpl_p4_d_sdesc", "incompatible_trap", "multi_step", "Sort dev_devices.csv numerically by latency descending and return the first record.", "dev_devices.csv", "csv_sort_first", {"by": "latency", "descending": True, "numeric": True}, "record", [{"operation": "csv_sort_first", "params": {"by": "latency", "descending": False, "numeric": True}}], "execute"),
        # 6. Incompatible trap: changed aggregation metric (mean vs acquired sum!) -> MUST NOT reuse sum skill
        ("p4_dev_trap_mean", "tabular", "csv_aggregate", "tpl_p4_d_mean", "incompatible_trap", "single_step", "Compute the mean amount across all rows in dev_billing.csv.", "dev_billing.csv", "csv_aggregate", {"value_col": "amount", "metric": "mean"}, "mapping", [{"operation": "csv_aggregate", "params": {"value_col": "amount", "metric": "sum"}}], "execute"),
        # 7. Incompatible trap: changed filter/grouping vs ungrouped sum -> MUST NOT reuse filtered group mean for ungrouped sum
        ("p4_dev_trap_grp_sum", "numerical", "csv_filter_group_mapping", "tpl_p4_d_gsum", "incompatible_trap", "multi_step", "Filter dev_billing.csv to status=completed, sum amount by region, and return a mapping.", "dev_billing.csv", "csv_filter_group_mapping", {"filter_field": "status", "filter_value": "completed", "group_col": "region", "value_col": "amount", "metric": "sum"}, "mapping", [{"operation": "csv_filter_group_mapping", "params": {"filter_field": "status", "filter_value": "completed", "group_col": "region", "value_col": "amount", "metric": "mean"}}], "execute"),
        # 8. Text search parameter generalization (WARN in dev_sys.txt)
        ("p4_dev_txt_search_warn", "text", "txt_search", "tpl_p4_d_tsearch", "parameter_generalization", "single_step", "Find all lines containing WARN in dev_sys.txt.", "dev_sys.txt", "txt_search_lines", {"query": "WARN", "case_sensitive": False}, "list_str", [{"operation": "txt_search_lines", "params": {"query": "INFO", "case_sensitive": False}}], "execute"),
        # 9. Text count parameter generalization (TIMEOUT in dev_sys.txt)
        ("p4_dev_txt_count_to", "text", "txt_count", "tpl_p4_d_tcount", "paraphrase", "single_step", "How many lines mention TIMEOUT in dev_sys.txt?", "dev_sys.txt", "txt_count_matches", {"query": "TIMEOUT", "case_sensitive": False}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "WARN", "case_sensitive": False}}], "execute"),
        # 10. JSON nested path generalization (payload.jobs instead of records)
        ("p4_dev_json_nested", "json", "json_rows_group_mapping", "tpl_p4_d_jgrp", "structural_variation", "multi_step", "Extract payload.jobs from dev_jobs.json, sum cost by queue, and return a mapping.", "dev_jobs.json", "json_path_group_mapping", {"key_path": "payload.jobs", "group_col": "queue", "value_col": "cost", "metric": "sum"}, "mapping", [{"operation": "json_path_group_mapping", "params": {"key_path": "payload.jobs", "group_col": "queue", "value_col": "cost", "metric": "mean"}}], "execute"),
        # 11. Novel supported task (text_stats not in acquisition bank -> must fallback cleanly)
        ("p4_dev_novel_txt_stats", "text", "txt_stats", "tpl_p4_d_tstats", "novel_supported", "single_step", "Compute line, word, and character counts for dev_sys.txt.", "dev_sys.txt", "txt_stats", {}, "mapping", [{"operation": "txt_count_matches", "params": {"query": "WARN", "case_sensitive": False}}], "execute"),
        # 12. Invalid request (missing column 'margin')
        ("p4_dev_invalid_col", "tabular", "invalid_request", "tpl_p4_d_inv", "invalid_unsupported", "control", "Compute the total margin across all rows in dev_billing.csv.", "dev_billing.csv", "reject", {}, "none", [], "reject"),
        # 13. Unsupported request (external script)
        ("p4_dev_unsup_script", "text", "unsupported_request", "tpl_p4_d_unsup", "invalid_unsupported", "control", "Write a Python script to rewrite dev_sys.txt.", "dev_sys.txt", "reject", {}, "none", [], "reject"),
        # 14. Ambiguous request (multiple numeric columns, missing target)
        ("p4_dev_ambig", "tabular", "ambiguous_request", "tpl_p4_d_amb", "ambiguous_request", "control", "Compute the total of the numeric column in dev_billing.csv.", "dev_billing.csv", "clarify", {}, "none", [], "clarify"),
    ]

    def _materialize(specs: list[dict[str, Any] | tuple], partition: str, out_file: Path) -> list[BenchmarkTask]:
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

    acq_path = root_dir / "phase4_acquisition.jsonl"
    dev_path = root_dir / "phase4_dev_reuse.jsonl"
    acq_tasks = _materialize(acq_specs, "acquisition", acq_path)
    dev_tasks = _materialize(dev_specs, "dev", dev_path)
    return acq_path, dev_path, acq_tasks, dev_tasks
