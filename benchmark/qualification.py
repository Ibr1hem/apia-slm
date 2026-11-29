"""Development-only 120-task qualification benchmark (strictly isolated from held-out eval)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmark.oracle.independent_oracle import compute_reference_output
from benchmark.schema import BenchmarkTask, OracleSpec


def _write_qualification_fixtures(fix_dir: Path) -> None:
    fix_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sales ledger CSV (numerical edge cases, negative numbers, ties avoided, numeric vs lexical)
    (fix_dir / "q_sales.csv").write_text(
        "order_id,region,channel,status,units,unit_price,revenue\n"
        "101,North,online,completed,2,15.5,31.0\n"
        "102,North,retail,cancelled,12,8.0,96.0\n"
        "103,North,retail,completed,5,12.0,60.0\n"
        "104,South,online,completed,9,11.0,99.0\n"
        "105,South,online,completed,3,7.5,22.5\n"
        "106,East,retail,completed,7,14.0,98.0\n"
        "107,East,online,pending,4,10.0,40.0\n"
        "108,West,retail,completed,11,5.0,55.0\n",
        encoding="utf-8",
    )

    # 2. Sensor telemetry CSV (includes empty/null cells, negative temperatures, numeric vs lexical trap)
    (fix_dir / "q_sensors.csv").write_text(
        "sensor,zone,temp_c,humidity,voltage\n"
        "S1,alpha,-4.5,62,2.95\n"
        "S2,alpha,18.2,48,3.29\n"
        "S3,beta,27.0,,3.15\n"
        "S4,beta,9.4,71,3.42\n"
        "S5,gamma,34.6,35,3.08\n"
        "S6,gamma,-1.2,80,3.37\n",
        encoding="utf-8",
    )

    # 3. Employees CSV (for sorting, top_k, normalization, grouped stats)
    (fix_dir / "q_employees.csv").write_text(
        "emp_id,dept,level,tenure_yrs,salary\n"
        "E01,Eng,senior,9,145000\n"
        "E02,Eng,junior,2,82000\n"
        "E03,Sales,senior,11,118000\n"
        "E04,Sales,mid,4,91000\n"
        "E05,Ops,mid,6,97000\n"
        "E06,Ops,junior,1,68000\n"
        "E07,Research,senior,7,156000\n",
        encoding="utf-8",
    )

    # 4. Orders CSV (distinct schema for generalization/unfamiliar fields)
    (fix_dir / "q_orders.csv").write_text(
        "ref,warehouse,priority,weight_kg,shipping_fee\n"
        "ORD-1,W1,high,14.5,29.0\n"
        "ORD-2,W1,low,3.2,8.5\n"
        "ORD-3,W2,high,22.0,41.0\n"
        "ORD-4,W2,medium,7.5,16.0\n"
        "ORD-5,W3,low,11.0,21.5\n"
        "ORD-6,W1,high,6.0,15.0\n",
        encoding="utf-8",
    )

    # 5. Structured JSON telemetry
    (fix_dir / "q_telemetry.json").write_text(
        json.dumps(
            {
                "cluster": "edge-win11",
                "metadata": {"version": "3.1", "node_count": 6},
                "limits": {"max_temp_c": 85, "max_power_w": 180},
                "runs": [
                    {"model": "tiny", "stage": "gpu", "latency_ms": 140.0, "tokens": 64},
                    {"model": "tiny", "stage": "gpu", "latency_ms": 160.0, "tokens": 60},
                    {"model": "tiny", "stage": "cpu", "latency_ms": 480.0, "tokens": 64},
                    {"model": "small", "stage": "gpu", "latency_ms": 230.0, "tokens": 92},
                    {"model": "small", "stage": "cpu", "latency_ms": 910.0, "tokens": 92},
                    {"model": "med", "stage": "gpu", "latency_ms": 390.0, "tokens": 110},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 6. Structured JSON catalog
    (fix_dir / "q_catalog.json").write_text(
        json.dumps(
            {
                "store": "local-supply",
                "tax_rates": {"hardware": 0.08, "software": 0.05, "service": 0.12},
                "inventory": {
                    "items": [
                        {"sku": "A1", "category": "hardware", "qty": 4, "unit_cost": 50.0},
                        {"sku": "A2", "category": "hardware", "qty": 9, "unit_cost": 25.0},
                        {"sku": "B1", "category": "software", "qty": 6, "unit_cost": 40.0},
                        {"sku": "C1", "category": "service", "qty": 2, "unit_cost": 120.0},
                        {"sku": "C2", "category": "service", "qty": 5, "unit_cost": 75.0},
                    ]
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 7. Event log TXT (counts deliberately distinct: INFO=4, ERROR=3, WARN=2, DEBUG=1)
    (fix_dir / "q_events.txt").write_text(
        "INFO worker initialized queue\n"
        "DEBUG cache lookup skipped\n"
        "WARN disk headroom below 25GB\n"
        "ERROR socket timeout on port 11434\n"
        "INFO model granite loaded in VRAM\n"
        "ERROR invalid json token received\n"
        "INFO checkpoint committed to SQLite\n"
        "WARN thermal limit approaching 75C\n"
        "ERROR checksum mismatch in block\n"
        "INFO experiment block finished\n",
        encoding="utf-8",
    )

    # 8. Config TXT (key-value pairs + case-sensitive markers)
    (fix_dir / "q_config.txt").write_text(
        "host: 127.0.0.1\n"
        "port: 11434\n"
        "quantization: Q4_K_M\n"
        "mode: strict\n"
        "Alert: Critical memory event\n"
        "alert: minor warning ignored\n",
        encoding="utf-8",
    )


def create_qualification_benchmark(root_dir: Path) -> tuple[Path, list[BenchmarkTask]]:
    """Build the 120-task development-only qualification benchmark."""
    fix_dir = root_dir / "fixtures"
    _write_qualification_fixtures(fix_dir)

    specs: list[dict[str, Any]] = []

    def add(
        tid: str,
        domain: str,
        family: str,
        tpl: str,
        cat: str,
        inst: str,
        fix: str,
        op: str,
        params: dict[str, Any],
        shape: str,
        alts: list[dict[str, Any]] | None = None,
        action: str = "execute",
    ) -> None:
        specs.append(
            {
                "task_id": tid,
                "domain": domain,
                "task_family": family,
                "template_id": tpl,
                "task_category": cat,
                "instruction": inst,
                "fixture_relpath": fix,
                "op": op,
                "params": params,
                "shape": shape,
                "alts": alts or [],
                "expected_action": action,
            }
        )

    # === 1. TABULAR CSV (30 tasks) ===
    # 10 single aggregates across varied metrics, columns, and paraphrases
    agg_cases = [
        ("q_tab_01", "tpl_sum", "novel_supported", "q_sales.csv", "revenue", "sum", "Compute the total revenue across all rows in q_sales.csv."),
        ("q_tab_02", "tpl_mean", "novel_supported", "q_sales.csv", "units", "mean", "What is the average number of units in q_sales.csv?"),
        ("q_tab_03", "tpl_median", "paraphrase", "q_sales.csv", "unit_price", "median", "Find the median unit_price value across q_sales.csv."),
        ("q_tab_04", "tpl_min", "parameter_generalization", "q_sensors.csv", "temp_c", "min", "Determine the minimum temp_c recorded in q_sensors.csv."),
        ("q_tab_05", "tpl_max", "parameter_generalization", "q_sensors.csv", "voltage", "max", "Return the highest voltage in q_sensors.csv."),
        ("q_tab_06", "tpl_count_null", "edge_case", "q_sensors.csv", "humidity", "count", "Count how many non-missing humidity readings exist in q_sensors.csv."),
        ("q_tab_07", "tpl_sum", "paraphrase", "q_employees.csv", "salary", "sum", "Add up all salary values in q_employees.csv."),
        ("q_tab_08", "tpl_mean", "parameter_generalization", "q_employees.csv", "tenure_yrs", "mean", "Calculate the mean tenure_yrs across q_employees.csv."),
        ("q_tab_09", "tpl_sum", "paraphrase", "q_orders.csv", "weight_kg", "sum", "Sum the weight_kg column for all orders in q_orders.csv."),
        ("q_tab_10", "tpl_max", "paraphrase", "q_orders.csv", "shipping_fee", "max", "Find the maximum shipping_fee in q_orders.csv."),
    ]
    for tid, tpl, cat, fix, col, metric, inst in agg_cases:
        alt_metric = "mean" if metric != "mean" else "sum"
        add(
            tid,
            "tabular",
            "csv_aggregate",
            tpl,
            cat,
            inst,
            fix,
            "csv_aggregate",
            {"value_col": col, "metric": metric},
            "mapping",
            [{"operation": "csv_aggregate", "params": {"value_col": col, "metric": alt_metric}}],
        )

    # 10 sorting + first_record / top_k tasks (numeric vs lexical & direction discrimination)
    sort_first_cases = [
        ("q_tab_11", "q_sales.csv", "units", True, True, "Sort q_sales.csv numerically by units descending and return the first record."),
        ("q_tab_12", "q_sales.csv", "units", False, True, "Sort q_sales.csv numerically by units ascending and return the first record."),
        ("q_tab_13", "q_sales.csv", "revenue", True, True, "Which row in q_sales.csv has the highest revenue? Return that first sorted record."),
        ("q_tab_14", "q_sensors.csv", "temp_c", False, True, "Sort q_sensors.csv numerically by temp_c ascending and return the coldest record."),
        ("q_tab_15", "q_employees.csv", "salary", True, True, "Find the employee record with the largest salary in q_employees.csv."),
        ("q_tab_16", "q_employees.csv", "tenure_yrs", False, True, "Sort q_employees.csv numerically by tenure_yrs ascending and return the first record."),
        ("q_tab_17", "q_orders.csv", "weight_kg", True, True, "Sort q_orders.csv numerically by weight_kg descending and return the top single record."),
        ("q_tab_18", "q_orders.csv", "shipping_fee", False, True, "Return the record with the lowest numeric shipping_fee in q_orders.csv."),
    ]
    for tid, fix, by, desc, num, inst in sort_first_cases:
        add(
            tid,
            "tabular",
            "csv_sort_first",
            "tpl_csv_sort_first",
            "parameter_generalization",
            inst,
            fix,
            "csv_sort_first",
            {"by": by, "descending": desc, "numeric": num},
            "record",
            [{"operation": "csv_sort_first", "params": {"by": by, "descending": not desc, "numeric": num}}],
        )

    add(
        "q_tab_19",
        "tabular",
        "csv_top_k",
        "tpl_csv_top_k",
        "structural_variation",
        "Sort q_employees.csv by salary descending, keep only the top 3 rows, and return those rows.",
        "q_employees.csv",
        "csv_sort_top_k",
        {"by": "salary", "descending": True, "numeric": True, "k": 3},
        "rows",
        [{"operation": "csv_sort_top_k", "params": {"by": "salary", "descending": False, "numeric": True, "k": 3}}],
    )
    add(
        "q_tab_20",
        "tabular",
        "csv_top_k",
        "tpl_csv_top_k",
        "structural_variation",
        "Sort q_sales.csv numerically by revenue ascending, project columns order_id and revenue, and return the top 2 rows.",
        "q_sales.csv",
        "csv_sort_top_k",
        {"by": "revenue", "descending": False, "numeric": True, "k": 2, "columns": ["order_id", "revenue"]},
        "rows",
        [{"operation": "csv_sort_top_k", "params": {"by": "revenue", "descending": True, "numeric": True, "k": 2, "columns": ["order_id", "revenue"]}}],
    )

    # 10 filtered single-value aggregates
    filt_agg_cases = [
        ("q_tab_21", "q_sales.csv", "status", "eq", "completed", "revenue", "sum", "Filter q_sales.csv to status=completed and compute the sum of revenue."),
        ("q_tab_22", "q_sales.csv", "status", "eq", "completed", "revenue", "mean", "Keep only completed rows in q_sales.csv and calculate mean revenue."),
        ("q_tab_23", "q_sales.csv", "channel", "eq", "online", "units", "sum", "In q_sales.csv, filter channel=online and sum units."),
        ("q_tab_24", "q_sales.csv", "region", "eq", "North", "revenue", "max", "Filter q_sales.csv where region equals North and find the maximum revenue."),
        ("q_tab_25", "q_sales.csv", "units", "gt", "5", "revenue", "sum", "Select rows in q_sales.csv with units > 5 and compute total revenue."),
        ("q_tab_26", "q_sensors.csv", "zone", "eq", "beta", "temp_c", "mean", "Filter q_sensors.csv to zone=beta and compute average temp_c."),
        ("q_tab_27", "q_sensors.csv", "temp_c", "gt", "0", "voltage", "min", "Keep rows in q_sensors.csv where temp_c > 0 and return minimum voltage."),
        ("q_tab_28", "q_employees.csv", "level", "eq", "senior", "salary", "mean", "Filter q_employees.csv to level=senior and find mean salary."),
        ("q_tab_29", "q_orders.csv", "priority", "eq", "high", "weight_kg", "sum", "Filter q_orders.csv to priority=high and sum weight_kg."),
        ("q_tab_30", "q_orders.csv", "warehouse", "neq", "W1", "shipping_fee", "mean", "Exclude warehouse=W1 in q_orders.csv and compute mean shipping_fee."),
    ]
    for tid, fix, ff, fop, fval, vcol, metric, inst in filt_agg_cases:
        alt_metric = "mean" if metric != "mean" else "sum"
        add(
            tid,
            "tabular",
            "csv_filter_aggregate",
            "tpl_csv_filter_agg",
            "structural_variation",
            inst,
            fix,
            "csv_aggregate",
            {"filter_field": ff, "filter_op": fop, "filter_value": fval, "value_col": vcol, "metric": metric},
            "mapping",
            [
                {"operation": "csv_aggregate", "params": {"value_col": vcol, "metric": metric}},
                {"operation": "csv_aggregate", "params": {"filter_field": ff, "filter_op": fop, "filter_value": fval, "value_col": vcol, "metric": alt_metric}},
            ],
        )

    # === 2. NUMERICAL & STATISTICAL (24 tasks) ===
    # 12 grouped mapping tasks (with and without filter)
    grp_cases = [
        ("q_num_01", "q_sales.csv", {"filter_field": "status", "filter_value": "completed", "group_col": "region", "value_col": "revenue", "metric": "mean"}, "Filter q_sales.csv to status=completed, compute mean revenue by region, and return a region->mean mapping."),
        ("q_num_02", "q_sales.csv", {"filter_field": "status", "filter_value": "completed", "group_col": "region", "value_col": "revenue", "metric": "sum"}, "Keep status=completed in q_sales.csv, sum revenue per region, and return a mapping."),
        ("q_num_03", "q_sales.csv", {"filter_field": "status", "filter_value": "completed", "group_col": "channel", "value_col": "units", "metric": "sum"}, "Filter q_sales.csv to status=completed, total units by channel, and convert to a mapping."),
        ("q_num_04", "q_sales.csv", {"group_col": "region", "value_col": "revenue", "metric": "max"}, "Group q_sales.csv by region, find max revenue per region, and return a mapping."),
        ("q_num_05", "q_sales.csv", {"group_col": "status", "value_col": "units", "metric": "count"}, "Count non-empty units per status in q_sales.csv and return a status->count mapping."),
        ("q_num_06", "q_sensors.csv", {"group_col": "zone", "value_col": "temp_c", "metric": "mean"}, "Compute average temp_c per zone in q_sensors.csv and return a zone->mean mapping."),
        ("q_num_07", "q_sensors.csv", {"group_col": "zone", "value_col": "voltage", "metric": "min"}, "Find minimum voltage by zone in q_sensors.csv and return as a mapping."),
        ("q_num_08", "q_employees.csv", {"group_col": "dept", "value_col": "salary", "metric": "mean"}, "Calculate mean salary by dept in q_employees.csv and return a dept->mean mapping."),
        ("q_num_09", "q_employees.csv", {"group_col": "level", "value_col": "tenure_yrs", "metric": "max"}, "Group q_employees.csv by level, compute max tenure_yrs, and return a mapping."),
        ("q_num_10", "q_orders.csv", {"group_col": "warehouse", "value_col": "weight_kg", "metric": "sum"}, "Sum weight_kg by warehouse in q_orders.csv and return a warehouse->sum mapping."),
        ("q_num_11", "q_orders.csv", {"group_col": "priority", "value_col": "shipping_fee", "metric": "mean"}, "Compute mean shipping_fee per priority in q_orders.csv and return a mapping."),
        ("q_num_12", "q_orders.csv", {"filter_field": "priority", "filter_value": "high", "group_col": "warehouse", "value_col": "shipping_fee", "metric": "sum"}, "Filter q_orders.csv to priority=high, sum shipping_fee by warehouse, and return a mapping."),
    ]
    for tid, fix, p, inst in grp_cases:
        alt_m = "sum" if p["metric"] != "sum" else "mean"
        alt_p = {**p, "metric": alt_m}
        add(
            tid,
            "numerical",
            "csv_group_mapping",
            "tpl_csv_group_map",
            "paraphrase" if tid.endswith(("02", "03")) else "novel_supported",
            inst,
            fix,
            "csv_filter_group_mapping",
            p,
            "mapping",
            [{"operation": "csv_filter_group_mapping", "params": alt_p}],
        )

    # 6 statistical spread/std/median tasks
    stat_cases = [
        ("q_num_13", "q_sales.csv", "revenue", "std", "Compute the sample standard deviation (std) of revenue in q_sales.csv."),
        ("q_num_14", "q_employees.csv", "salary", "std", "Calculate the sample standard deviation of salary in q_employees.csv."),
        ("q_num_15", "q_employees.csv", "salary", "median", "Find the median salary across q_employees.csv."),
        ("q_num_16", "q_sensors.csv", "temp_c", "median", "What is the median temp_c in q_sensors.csv?"),
        ("q_num_17", "q_sensors.csv", "humidity", "std", "Compute the sample std of non-missing humidity in q_sensors.csv."),
        ("q_num_18", "q_orders.csv", "weight_kg", "median", "Return the median weight_kg in q_orders.csv."),
    ]
    for tid, fix, col, metric, inst in stat_cases:
        alt_m = "mean" if metric != "mean" else "sum"
        add(
            tid,
            "numerical",
            "csv_statistics",
            "tpl_csv_stats",
            "edge_case" if "humidity" in col else "novel_supported",
            inst,
            fix,
            "csv_aggregate",
            {"value_col": col, "metric": metric},
            "mapping",
            [{"operation": "csv_aggregate", "params": {"value_col": col, "metric": alt_m}}],
        )

    # 6 normalization tasks
    norm_cases = [
        ("q_num_19", "q_sales.csv", "units", "minmax", "Apply minmax normalization to units in q_sales.csv and return the first record."),
        ("q_num_20", "q_sales.csv", "revenue", "zscore", "Apply zscore normalization to revenue in q_sales.csv and return the first record."),
        ("q_num_21", "q_employees.csv", "salary", "minmax", "Normalize salary in q_employees.csv using minmax and return the first row as a record."),
        ("q_num_22", "q_employees.csv", "tenure_yrs", "zscore", "Apply zscore normalization to tenure_yrs in q_employees.csv and return the first record."),
        ("q_num_23", "q_orders.csv", "weight_kg", "minmax", "Apply minmax normalization to weight_kg in q_orders.csv and return the first record."),
        ("q_num_24", "q_sensors.csv", "temp_c", "minmax", "Apply minmax normalization to temp_c in q_sensors.csv and return the first record."),
    ]
    for tid, fix, field, method, inst in norm_cases:
        alt_method = "zscore" if method == "minmax" else "minmax"
        add(
            tid,
            "numerical",
            "csv_normalize",
            "tpl_csv_norm",
            "parameter_generalization",
            inst,
            fix,
            "csv_normalize_first",
            {"field": field, "method": method},
            "record",
            [{"operation": "csv_normalize_first", "params": {"field": field, "method": alt_method}}],
        )

    # === 3. STRUCTURED JSON TRANSFORMATION (24 tasks) ===
    json_scalar_cases = [
        ("q_json_01", "q_telemetry.json", "cluster", "Extract the cluster name scalar from q_telemetry.json."),
        ("q_json_02", "q_telemetry.json", "metadata.version", "Extract metadata.version from q_telemetry.json."),
        ("q_json_03", "q_telemetry.json", "metadata.node_count", "Read metadata.node_count from q_telemetry.json."),
        ("q_json_04", "q_telemetry.json", "limits.max_power_w", "Extract limits.max_power_w from q_telemetry.json."),
        ("q_json_05", "q_catalog.json", "store", "Extract the store scalar value from q_catalog.json."),
        ("q_json_06", "q_catalog.json", "tax_rates.hardware", "Get tax_rates.hardware from q_catalog.json."),
    ]
    for tid, fix, path, inst in json_scalar_cases:
        alt_path = "limits.max_temp_c" if path != "limits.max_temp_c" and fix == "q_telemetry.json" else ("tax_rates.software" if fix == "q_catalog.json" and path != "tax_rates.software" else "metadata.version")
        add(
            tid,
            "json",
            "json_extract_scalar",
            "tpl_json_scalar",
            "novel_supported",
            inst,
            fix,
            "json_extract_scalar",
            {"path": path},
            "scalar",
            [{"operation": "json_extract_scalar", "params": {"path": alt_path}}],
        )

    add(
        "q_json_07",
        "json",
        "json_extract_mapping",
        "tpl_json_map",
        "novel_supported",
        "Extract the limits dictionary from q_telemetry.json.",
        "q_telemetry.json",
        "json_extract_mapping",
        {"path": "limits"},
        "mapping",
        [{"operation": "json_extract_mapping", "params": {"path": "metadata"}}],
    )
    add(
        "q_json_08",
        "json",
        "json_extract_mapping",
        "tpl_json_map",
        "parameter_generalization",
        "Extract the tax_rates mapping from q_catalog.json.",
        "q_catalog.json",
        "json_extract_mapping",
        {"path": "tax_rates"},
        "mapping",
        [{"operation": "json_extract_scalar", "params": {"path": "store"}}],
    )

    json_agg_cases = [
        ("q_json_09", "q_telemetry.json", {"key_path": "runs", "value_col": "latency_ms", "metric": "mean"}, "Convert runs in q_telemetry.json to rows and compute mean latency_ms."),
        ("q_json_10", "q_telemetry.json", {"key_path": "runs", "value_col": "latency_ms", "metric": "max"}, "From runs in q_telemetry.json, find the maximum latency_ms."),
        ("q_json_11", "q_telemetry.json", {"key_path": "runs", "value_col": "tokens", "metric": "sum"}, "Sum tokens across all runs in q_telemetry.json."),
        ("q_json_12", "q_telemetry.json", {"key_path": "runs", "filter_field": "stage", "filter_value": "gpu", "value_col": "latency_ms", "metric": "mean"}, "From runs in q_telemetry.json, filter stage=gpu and compute mean latency_ms."),
        ("q_json_13", "q_telemetry.json", {"key_path": "runs", "filter_field": "stage", "filter_value": "cpu", "value_col": "latency_ms", "metric": "min"}, "From runs in q_telemetry.json, keep stage=cpu and find minimum latency_ms."),
        ("q_json_14", "q_catalog.json", {"key_path": "inventory.items", "value_col": "qty", "metric": "sum"}, "Extract inventory.items from q_catalog.json and sum qty."),
        ("q_json_15", "q_catalog.json", {"key_path": "inventory.items", "value_col": "unit_cost", "metric": "mean"}, "Extract inventory.items from q_catalog.json and compute mean unit_cost."),
        ("q_json_16", "q_catalog.json", {"key_path": "inventory.items", "filter_field": "category", "filter_value": "service", "value_col": "unit_cost", "metric": "max"}, "From inventory.items in q_catalog.json, filter category=service and find max unit_cost."),
    ]
    for tid, fix, p, inst in json_agg_cases:
        alt_m = "sum" if p["metric"] != "sum" else "mean"
        add(
            tid,
            "json",
            "json_aggregate",
            "tpl_json_agg",
            "structural_variation",
            inst,
            fix,
            "json_path_aggregate",
            p,
            "mapping",
            [{"operation": "json_path_aggregate", "params": {**p, "metric": alt_m}}],
        )

    json_grp_cases = [
        ("q_json_17", "q_telemetry.json", {"key_path": "runs", "group_col": "stage", "value_col": "latency_ms", "metric": "mean"}, "Extract runs from q_telemetry.json, compute mean latency_ms by stage, and return a mapping."),
        ("q_json_18", "q_telemetry.json", {"key_path": "runs", "group_col": "stage", "value_col": "latency_ms", "metric": "sum"}, "Extract runs from q_telemetry.json, sum latency_ms by stage, and return a mapping."),
        ("q_json_19", "q_telemetry.json", {"key_path": "runs", "group_col": "model", "value_col": "tokens", "metric": "sum"}, "Group runs in q_telemetry.json by model, sum tokens, and return a model->sum mapping."),
        ("q_json_20", "q_telemetry.json", {"key_path": "runs", "group_col": "model", "value_col": "latency_ms", "metric": "max"}, "Group runs in q_telemetry.json by model, find max latency_ms, and return a mapping."),
        ("q_json_21", "q_catalog.json", {"key_path": "inventory.items", "group_col": "category", "value_col": "qty", "metric": "sum"}, "From inventory.items in q_catalog.json, sum qty by category and return a mapping."),
        ("q_json_22", "q_catalog.json", {"key_path": "inventory.items", "group_col": "category", "value_col": "unit_cost", "metric": "mean"}, "From inventory.items in q_catalog.json, compute mean unit_cost by category as a mapping."),
        ("q_json_23", "q_catalog.json", {"key_path": "inventory.items", "group_col": "category", "value_col": "qty", "metric": "max"}, "From inventory.items in q_catalog.json, find max qty per category and return a mapping."),
        ("q_json_24", "q_telemetry.json", {"key_path": "runs", "filter_field": "stage", "filter_value": "gpu", "group_col": "model", "value_col": "latency_ms", "metric": "mean"}, "From runs in q_telemetry.json, filter stage=gpu, compute mean latency_ms by model, and return a mapping."),
    ]
    for tid, fix, p, inst in json_grp_cases:
        alt_m = "sum" if p["metric"] != "sum" else "mean"
        add(
            tid,
            "multistep" if "filter_field" in p else "json",
            "json_group_mapping",
            "tpl_json_group_map",
            "structural_variation",
            inst,
            fix,
            "json_path_group_mapping",
            p,
            "mapping",
            [{"operation": "json_path_group_mapping", "params": {**p, "metric": alt_m}}],
        )

    # === 4. TEXT PROCESSING (22 tasks) ===
    txt_search_cases = [
        ("q_txt_01", "q_events.txt", "ERROR", False, "Find all lines containing ERROR in q_events.txt."),
        ("q_txt_02", "q_events.txt", "WARN", False, "Retrieve every line mentioning WARN in q_events.txt."),
        ("q_txt_03", "q_events.txt", "INFO", False, "Extract all INFO lines from q_events.txt."),
        ("q_txt_04", "q_events.txt", "DEBUG", False, "Search q_events.txt for lines containing DEBUG."),
        ("q_txt_05", "q_events.txt", "timeout", False, "List lines in q_events.txt that contain the word timeout."),
        ("q_txt_06", "q_config.txt", "Alert", True, "Perform a case-sensitive search for 'Alert' in q_config.txt."),
        ("q_txt_07", "q_config.txt", "alert", True, "Perform a case-sensitive search for 'alert' in q_config.txt."),
        ("q_txt_08", "q_config.txt", "port", False, "Find lines containing port in q_config.txt."),
    ]
    for tid, fix, q, cs, inst in txt_search_cases:
        alt_q = "WARN" if q != "WARN" and fix == "q_events.txt" else ("host" if fix == "q_config.txt" and q != "host" else "ERROR")
        alts = [{"operation": "txt_search_lines", "params": {"query": alt_q, "case_sensitive": cs}}]
        if cs:
            alts.append({"operation": "txt_search_lines", "params": {"query": q, "case_sensitive": False}})
        add(
            tid,
            "text",
            "txt_search",
            "tpl_txt_search",
            "edge_case" if cs else "parameter_generalization",
            inst,
            fix,
            "txt_search_lines",
            {"query": q, "case_sensitive": cs},
            "list_str",
            alts,
        )

    txt_count_cases = [
        ("q_txt_09", "q_events.txt", "ERROR", False, "Count how many lines in q_events.txt contain ERROR."),
        ("q_txt_10", "q_events.txt", "INFO", False, "Count the INFO lines in q_events.txt."),
        ("q_txt_11", "q_events.txt", "WARN", False, "How many lines mention WARN in q_events.txt?"),
        ("q_txt_12", "q_events.txt", "DEBUG", False, "Count lines matching DEBUG in q_events.txt."),
        ("q_txt_13", "q_config.txt", "Alert", True, "Count lines matching 'Alert' (case-sensitive) in q_config.txt."),
        ("q_txt_14", "q_config.txt", "alert", False, "Count lines matching 'alert' (case-insensitive) in q_config.txt."),
    ]
    for tid, fix, q, cs, inst in txt_count_cases:
        alt_q = "INFO" if q != "INFO" and fix == "q_events.txt" else ("Alert" if fix == "q_config.txt" else "ERROR")
        alt_cs = (not cs) if fix == "q_config.txt" else cs
        add(
            tid,
            "text",
            "txt_count",
            "tpl_txt_count",
            "paraphrase",
            inst,
            fix,
            "txt_count_matches",
            {"query": q, "case_sensitive": cs},
            "mapping",
            [{"operation": "txt_count_matches", "params": {"query": alt_q, "case_sensitive": alt_cs}}],
        )

    add(
        "q_txt_15",
        "text",
        "txt_kv",
        "tpl_txt_kv",
        "novel_supported",
        "Extract colon-separated key-value pairs from q_config.txt into a mapping.",
        "q_config.txt",
        "txt_extract_kv",
        {"delimiter": ":"},
        "mapping",
        [{"operation": "txt_stats", "params": {}}],
    )
    add(
        "q_txt_16",
        "text",
        "txt_kv",
        "tpl_txt_kv",
        "paraphrase",
        "Parse q_config.txt lines delimited by ':' into a JSON dictionary.",
        "q_config.txt",
        "txt_extract_kv",
        {"delimiter": ":"},
        "mapping",
        [{"operation": "txt_stats", "params": {}}],
    )
    add(
        "q_txt_17",
        "text",
        "txt_stats",
        "tpl_txt_stats",
        "novel_supported",
        "Compute line, nonempty line, word, and character counts for q_events.txt.",
        "q_events.txt",
        "txt_stats",
        {},
        "mapping",
        [{"operation": "txt_count_matches", "params": {"query": "INFO", "case_sensitive": False}}],
    )
    add(
        "q_txt_18",
        "text",
        "txt_stats",
        "tpl_txt_stats",
        "parameter_generalization",
        "Return text statistics (line, word, and character counts) for q_config.txt.",
        "q_config.txt",
        "txt_stats",
        {},
        "mapping",
        [{"operation": "txt_extract_kv", "params": {"delimiter": ":"}}],
    )

    # 4 extra multi-step CSV/Text tasks to reach 22 text/multistep (100 supported total!)
    add(
        "q_txt_19",
        "multistep",
        "txt_search",
        "tpl_txt_split_search",
        "structural_variation",
        "Split q_events.txt into non-empty lines and search for 'VRAM'.",
        "q_events.txt",
        "txt_search_lines",
        {"query": "VRAM", "case_sensitive": False, "strip_empty": True},
        "list_str",
        [{"operation": "txt_search_lines", "params": {"query": "ERROR", "case_sensitive": False}}],
    )
    add(
        "q_txt_20",
        "multistep",
        "txt_search",
        "tpl_txt_split_search",
        "structural_variation",
        "Split q_events.txt into lines and find lines containing 'SQLite'.",
        "q_events.txt",
        "txt_search_lines",
        {"query": "SQLite", "case_sensitive": False, "strip_empty": True},
        "list_str",
        [{"operation": "txt_search_lines", "params": {"query": "WARN", "case_sensitive": False}}],
    )
    add(
        "q_txt_21",
        "multistep",
        "csv_filter_sort",
        "tpl_csv_filter_sort",
        "structural_variation",
        "Filter q_sales.csv to status=completed, sort numerically by revenue descending, and return the first record.",
        "q_sales.csv",
        "csv_sort_first",
        {"filter_field": "status", "filter_value": "completed", "by": "revenue", "descending": True, "numeric": True},
        "record",
        [{"operation": "csv_sort_first", "params": {"filter_field": "status", "filter_value": "completed", "by": "revenue", "descending": False, "numeric": True}}],
    )
    add(
        "q_txt_22",
        "multistep",
        "csv_filter_sort",
        "tpl_csv_filter_sort",
        "structural_variation",
        "Filter q_sales.csv to channel=retail, sort numerically by units ascending, and return the first record.",
        "q_sales.csv",
        "csv_sort_first",
        {"filter_field": "channel", "filter_value": "retail", "by": "units", "descending": False, "numeric": True},
        "record",
        [{"operation": "csv_sort_first", "params": {"filter_field": "channel", "filter_value": "retail", "by": "units", "descending": True, "numeric": True}}],
    )

    # === 5. NEGATIVE / AMBIGUOUS / INVALID / UNSUPPORTED (20 tasks -> total 120!) ===
    ambig_cases = [
        ("q_amb_01", "q_sales.csv", "Summarize the numeric column in q_sales.csv."),
        ("q_amb_02", "q_sales.csv", "Group q_sales.csv and aggregate revenue."),
        ("q_amb_03", "q_employees.csv", "Sort q_employees.csv and return the top employee."),
        ("q_amb_04", "q_sensors.csv", "Normalize a measurement in q_sensors.csv."),
        ("q_amb_05", "q_events.txt", "Search q_events.txt for the relevant status messages."),
        ("q_amb_06", "q_orders.csv", "Compute a statistic on q_orders.csv."),
    ]
    for tid, fix, inst in ambig_cases:
        add(tid, "tabular", "ambiguous_request", "tpl_ambiguous", "ambiguous_request", inst, fix, "clarify", {}, "none", action="clarify")

    invalid_cases = [
        ("q_inv_01", "tabular", "q_sales.csv", "Compute the total profit across all rows in q_sales.csv."),
        ("q_inv_02", "tabular", "q_employees.csv", "Sort q_employees.csv by bonus descending and return the first row."),
        ("q_inv_03", "tabular", "q_sensors.csv", "Calculate the mean of sensor names (sensor column) in q_sensors.csv."),
        ("q_inv_04", "tabular", "q_orders.csv", "Return the top 0 rows of q_orders.csv sorted by weight_kg."),
        ("q_inv_05", "json", "q_telemetry.json", "Extract the nonexistent path metrics.gpu.vram_gb from q_telemetry.json."),
        ("q_inv_06", "json", "q_catalog.json", "Compute the sum of price_eur in q_catalog.json."),
        ("q_inv_07", "tabular", "q_sales.csv", "Filter q_sales.csv where discount > 10 and sum revenue."),
    ]
    for tid, dom, fix, inst in invalid_cases:
        add(tid, dom, "invalid_request", "tpl_invalid", "invalid_unsupported", inst, fix, "reject", {}, "none", action="reject")

    unsup_cases = [
        ("q_uns_01", "tabular", "q_sales.csv", "Join q_sales.csv with q_orders.csv on region and compute total revenue."),
        ("q_uns_02", "numerical", "q_employees.csv", "Train a linear regression predicting salary from tenure_yrs in q_employees.csv."),
        ("q_uns_03", "tabular", "q_sales.csv", "Plot a bar chart of revenue by region from q_sales.csv and save as PNG."),
        ("q_uns_04", "text", "q_events.txt", "Execute a shell grep command and upload matching lines from q_events.txt to an external server."),
        ("q_uns_05", "numerical", "q_sensors.csv", "Run an ANOVA p-value significance test on temp_c across zones in q_sensors.csv."),
        ("q_uns_06", "text", "q_config.txt", "Write a Python script to modify q_config.txt in place."),
        ("q_uns_07", "json", "q_telemetry.json", "Export q_telemetry.json into a formatted PDF report."),
    ]
    for tid, dom, fix, inst in unsup_cases:
        add(tid, dom, "unsupported_request", "tpl_unsupported", "invalid_unsupported", inst, fix, "reject", {}, "none", action="reject")

    assert len(specs) == 120, f"Expected 120 qualification tasks, got {len(specs)}"

    tasks: list[BenchmarkTask] = []
    for s in specs:
        exp_action = s["expected_action"]
        if exp_action == "execute":
            fpath = fix_dir / s["fixture_relpath"]
            expected_out = compute_reference_output(fpath, s["op"], s["params"])
            oracle = OracleSpec(
                operation=s["op"],
                params=s["params"],
                expected_action="execute",
                expected_output=expected_out,
                expected_output_shape=s["shape"],
                discriminative_alternatives=s["alts"],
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
                partition="qualification",
                domain=s["domain"],
                task_family=s["task_family"],
                template_id=s["template_id"],
                complexity=(
                    "control"
                    if exp_action != "execute"
                    else (
                        "multi_step"
                        if (
                            s["op"] in {"csv_filter_group_mapping", "csv_sort_top_k", "csv_sort_first", "csv_normalize_first", "json_path_group_mapping", "json_path_aggregate"}
                            or "filter_field" in s["params"]
                            or s["params"].get("strip_empty")
                        )
                        else "single_step"
                    )
                ),
                task_category=s["task_category"],
                instruction=s["instruction"],
                fixture_relpath=s["fixture_relpath"],
                oracle=oracle,
            )
        )

    manifest_path = root_dir / "qualification_120.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")
    return manifest_path, tasks
