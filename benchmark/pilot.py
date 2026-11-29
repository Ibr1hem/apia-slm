"""Development-only pilot benchmark builder (NEVER used as final held-out evaluation)."""

from __future__ import annotations

import json
from pathlib import Path

from benchmark.oracle.independent_oracle import compute_reference_output
from benchmark.schema import BenchmarkTask, OracleSpec


def create_dev_pilot_benchmark(root_dir: Path) -> tuple[Path, list[BenchmarkTask]]:
    """Create a small dev-only pilot dataset with discriminative fixtures and independent oracle truths."""
    fixtures_dir = root_dir / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    # Discriminative CSV fixtures (numeric values avoid lexical/numeric collisions and asc/desc collisions)
    (fixtures_dir / "sales_dev.csv").write_text(
        "region,status,units,revenue\n"
        "North,completed,2,10.5\n"
        "North,cancelled,5,99.0\n"
        "South,completed,10,25.5\n"
        "South,completed,4,14.5\n"
        "East,completed,3,8.0\n",
        encoding="utf-8",
    )
    (fixtures_dir / "inventory_dev.csv").write_text(
        "item,category,price,stock\n"
        "WidgetA,hardware,12.5,2\n"
        "WidgetB,hardware,3.0,10\n"
        "CableC,accessory,25.0,5\n"
        "AdapterD,accessory,7.5,1\n",
        encoding="utf-8",
    )
    (fixtures_dir / "metrics_dev.json").write_text(
        json.dumps(
            {
                "service": "local-edge",
                "summary": {"latency_ms": 42.5},
                "records": [
                    {"env": "prod", "cost": 18.0},
                    {"env": "prod", "cost": 12.0},
                    {"env": "dev", "cost": 5.0},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (fixtures_dir / "logs_dev.txt").write_text(
        "INFO: service started on port 11434\n"
        "WARN: memory pressure threshold reached\n"
        "ERROR: timeout while reading socket\n"
        "INFO: request completed successfully\n"
        "ERROR: invalid payload schema\n"
        "INFO: health check passed\n",
        encoding="utf-8",
    )

    specs: list[dict] = [
        {
            "task_id": "dev_csv_sum_01",
            "domain": "tabular",
            "task_family": "csv_agg",
            "template_id": "tpl_csv_sum",
            "task_category": "novel_supported",
            "instruction": "Compute the total revenue across all rows in sales_dev.csv.",
            "fixture_relpath": "sales_dev.csv",
            "op": "csv_aggregate",
            "params": {"value_col": "revenue", "metric": "sum"},
            "shape": "mapping",
            "alts": [
                {"operation": "csv_aggregate", "params": {"value_col": "revenue", "metric": "mean"}},
                {"operation": "csv_aggregate", "params": {"value_col": "units", "metric": "sum"}},
            ],
        },
        {
            "task_id": "dev_csv_group_mean_01",
            "domain": "numerical",
            "task_family": "csv_group_agg",
            "template_id": "tpl_csv_group_mean",
            "task_category": "novel_supported",
            "instruction": "Filter sales_dev.csv to status=completed, compute mean revenue by region, and return a region mapping.",
            "fixture_relpath": "sales_dev.csv",
            "op": "csv_filter_group_mapping",
            "params": {
                "filter_field": "status",
                "filter_value": "completed",
                "group_col": "region",
                "value_col": "revenue",
                "metric": "mean",
            },
            "shape": "mapping",
            "alts": [
                {
                    "operation": "csv_filter_group_mapping",
                    "params": {
                        "filter_field": "status",
                        "filter_value": "completed",
                        "group_col": "region",
                        "value_col": "revenue",
                        "metric": "sum",
                    },
                },
                {
                    "operation": "csv_filter_group_mapping",
                    "params": {"group_col": "region", "value_col": "revenue", "metric": "mean"},
                },
            ],
        },
        {
            "task_id": "dev_csv_sort_desc_01",
            "domain": "tabular",
            "task_family": "csv_sort",
            "template_id": "tpl_csv_sort_num",
            "task_category": "incompatible_trap",
            "instruction": "Sort inventory_dev.csv numerically by stock descending and return the first record.",
            "fixture_relpath": "inventory_dev.csv",
            "op": "csv_sort_first",
            "params": {"by": "stock", "descending": True, "numeric": True},
            "shape": "record",
            "alts": [
                {"operation": "csv_sort_first", "params": {"by": "stock", "descending": False, "numeric": True}},
                {"operation": "csv_sort_first", "params": {"by": "stock", "descending": True, "numeric": False}},
                {"operation": "csv_sort_first", "params": {"by": "price", "descending": True, "numeric": True}},
            ],
        },
        {
            "task_id": "dev_csv_norm_01",
            "domain": "numerical",
            "task_family": "csv_normalize",
            "template_id": "tpl_csv_norm",
            "task_category": "edge_case",
            "instruction": "Apply minmax normalization to price in inventory_dev.csv and return the first record.",
            "fixture_relpath": "inventory_dev.csv",
            "op": "csv_normalize_first",
            "params": {"field": "price"},
            "shape": "record",
            "alts": [],
        },
        {
            "task_id": "dev_json_group_01",
            "domain": "json",
            "task_family": "json_agg",
            "template_id": "tpl_json_group",
            "task_category": "structural_variation",
            "instruction": "Extract records from metrics_dev.json, sum cost grouped by env, and return a mapping.",
            "fixture_relpath": "metrics_dev.json",
            "op": "json_path_group_mapping",
            "params": {"key_path": "records", "group_col": "env", "value_col": "cost", "metric": "sum"},
            "shape": "mapping",
            "alts": [
                {
                    "operation": "json_path_group_mapping",
                    "params": {"key_path": "records", "group_col": "env", "value_col": "cost", "metric": "mean"},
                }
            ],
        },
        {
            "task_id": "dev_txt_search_01",
            "domain": "text",
            "task_family": "txt_search",
            "template_id": "tpl_txt_search",
            "task_category": "novel_supported",
            "instruction": "Find all lines containing ERROR in logs_dev.txt.",
            "fixture_relpath": "logs_dev.txt",
            "op": "txt_search_lines",
            "params": {"query": "ERROR", "case_sensitive": False},
            "shape": "list_str",
            "alts": [{"operation": "txt_search_lines", "params": {"query": "INFO", "case_sensitive": False}}],
        },
        {
            "task_id": "dev_txt_count_01",
            "domain": "text",
            "task_family": "txt_count",
            "template_id": "tpl_txt_count",
            "task_category": "paraphrase",
            "instruction": "Count how many lines mention INFO in logs_dev.txt.",
            "fixture_relpath": "logs_dev.txt",
            "op": "txt_count_matches",
            "params": {"query": "INFO", "case_sensitive": False},
            "shape": "mapping",
            "alts": [{"operation": "txt_count_matches", "params": {"query": "ERROR", "case_sensitive": False}}],
        },
        {
            "task_id": "dev_invalid_missing_col_01",
            "domain": "tabular",
            "task_family": "invalid_request",
            "template_id": "tpl_invalid_col",
            "task_category": "invalid_unsupported",
            "instruction": "Compute the total profit in sales_dev.csv.",
            "fixture_relpath": "sales_dev.csv",
            "expected_action": "reject",
            "shape": "none",
        },
        {
            "task_id": "dev_ambiguous_01",
            "domain": "tabular",
            "task_family": "ambiguous_request",
            "template_id": "tpl_ambig",
            "task_category": "ambiguous_request",
            "instruction": "Summarize the numeric column in sales_dev.csv.",
            "fixture_relpath": "sales_dev.csv",
            "expected_action": "clarify",
            "shape": "none",
        },
    ]

    tasks: list[BenchmarkTask] = []
    for s in specs:
        exp_action = s.get("expected_action", "execute")
        if exp_action == "execute":
            fpath = fixtures_dir / s["fixture_relpath"]
            expected_out = compute_reference_output(fpath, s["op"], s["params"])
            oracle = OracleSpec(
                operation=s["op"],
                params=s["params"],
                expected_action="execute",
                expected_output=expected_out,
                expected_output_shape=s["shape"],
                discriminative_alternatives=s.get("alts", []),
            )
        else:
            oracle = OracleSpec(
                operation=exp_action,
                params={},
                expected_action=exp_action,
                expected_output=None,
                expected_output_shape="none",
            )
        tasks.append(
            BenchmarkTask(
                task_id=s["task_id"],
                partition="dev",
                domain=s["domain"],
                task_family=s["task_family"],
                template_id=s["template_id"],
                complexity=(
                    "control"
                    if exp_action != "execute"
                    else ("multi_step" if s["op"] in {"csv_filter_group_mapping", "csv_sort_first", "csv_normalize_first", "json_path_group_mapping"} else "single_step")
                ),
                task_category=s["task_category"],
                instruction=s["instruction"],
                fixture_relpath=s["fixture_relpath"],
                oracle=oracle,
            )
        )

    manifest_path = root_dir / "dev_pilot.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")
    return manifest_path, tasks


def load_benchmark_tasks(jsonl_path: Path) -> list[BenchmarkTask]:
    """Load benchmark tasks from JSONL."""
    tasks: list[BenchmarkTask] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(BenchmarkTask.model_validate_json(line))
    return tasks
