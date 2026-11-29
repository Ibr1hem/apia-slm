"""B0: Model-independent conventional deterministic workflow router (0 LLM, 0 embeddings, 0 learned memory)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from apia.baselines.types import BaselineTrace
from apia.binding.binders import DeterministicBinder
from apia.contracts import (
    ArtifactKind,
    ExecutionOutcome,
    ExecutionPlan,
    FailureCategory,
    PlanStep,
    StageTimings,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.understanding import TaskUnderstanding


class B0DeterministicRouter:
    """Manually authored rule-based workflow router over the shared deterministic registry (frozen after Phase 5)."""

    @staticmethod
    def export_manual_workflow_inventory() -> dict[str, Any]:
        """Machine-readable inventory of manually authored B0 workflows, rules, and extractors."""
        return {
            "router_revision": "phase5_frozen_b0",
            "uses_llm": False,
            "uses_embeddings": False,
            "uses_learned_memory": False,
            "parameter_extractors": [
                {"name": "_col_finder", "mechanism": "word-boundary match against InputArtifact.columns"},
                {"name": "_extract_filter", "operators": ["eq", "neq", "gt", "lt", "gte", "lte"], "cue_keywords": ["filter", "where", "keep ", "exclude ", "!=", ">=", "<=", ">", "<", "="]},
                {"name": "_extract_text_query", "mechanism": "single quoted string OR regex '(containing|mentioning|mention|matching|match|for) <token>'"},
                {"name": "TaskUnderstanding.analyze", "shared_signals": ["metric_cues", "sort_dir", "output_shape", "explicit_k", "json_paths", "missing_cues", "ambig"]},
            ],
            "authored_workflows": [
                {"rule": "csv_normalize_first", "domain": "csv", "tools": ["read_csv", "normalize_column", "first_record"], "triggers": ["normalize", "minmax", "zscore"]},
                {"rule": "csv_sort_top_k", "domain": "csv", "tools": ["read_csv", "sort_rows", "top_k"], "triggers": ["sort/rank/top/highest/lowest + explicit_k"]},
                {"rule": "csv_sort_first", "domain": "csv", "tools": ["read_csv", "sort_rows", "first_record"], "triggers": ["sort/rank/first record/highest/lowest"]},
                {"rule": "csv_group_mapping", "domain": "csv", "tools": ["read_csv", "(optional filter_rows)", "group_aggregate", "records_to_mapping"], "triggers": ["grouped by/by/per + metric"]},
                {"rule": "csv_aggregate", "domain": "csv", "tools": ["read_csv", "(optional filter_rows)", "aggregate"], "triggers": ["explicit_metric_cues (1)"]},
                {"rule": "json_rows_group_mapping", "domain": "json", "tools": ["read_json", "json_to_rows", "group_aggregate", "records_to_mapping"], "triggers": ["json_top_keys/dotpath + group + metric"]},
                {"rule": "json_rows_aggregate", "domain": "json", "tools": ["read_json", "json_to_rows", "aggregate"], "triggers": ["'row' + metric + json key"]},
                {"rule": "json_extract_path", "domain": "json", "tools": ["read_json", "extract_json_path"], "triggers": ["1 dotpath or json_top_key"]},
                {"rule": "txt_stats", "domain": "txt|md", "tools": ["read_text", "text_stats"], "triggers": ["word", "character", "char count", "text stats", "statistics"]},
                {"rule": "txt_extract_kv", "domain": "txt|md", "tools": ["read_text", "extract_key_values"], "triggers": ["key-value", "key value", "key:value", "extract keys"]},
                {"rule": "txt_count", "domain": "txt|md", "tools": ["read_text", "count_matches"], "triggers": ["how many", "count", "number of"]},
                {"rule": "txt_search", "domain": "txt|md", "tools": ["read_text", "search_text"], "triggers": ["extracted text query"]},
            ],
            "unauthored_supported_multi_op_combinations": [
                "csv_group_sort_first (group_aggregate -> sort_rows -> first_record)",
                "csv_filter_sort_first (unsupported by B0 when sort + filter phrasing absent or combined unconventionally)",
                "csv_filter_sort_top_k (filter_rows -> sort_rows -> top_k)",
                "json_rows_filter_aggregate / json_rows_filter_group_mapping",
                "csv_select_columns_sort_top_k",
            ],
        }

    def __init__(self, executor: DeterministicExecutor) -> None:
        self.executor = executor
        self._col_finder = DeterministicBinder._find_mentioned_columns

    @staticmethod
    def _evt(events: list[dict[str, Any]], t0: float, name: str, **details: Any) -> None:
        events.append({"t_ms": round((time.perf_counter() - t0) * 1000.0, 3), "event": name, **details})

    @staticmethod
    def _extract_filter(inst: str, cols: list[str]) -> tuple[str, str, str] | None:
        low = inst.lower()
        # Only detect explicit filter clauses
        if not any(w in low for w in ("filter", "where", "keep ", "exclude ", " != ", ">=", "<=", " > ", " < ", "=")):
            return None
        for op_name, pat in [
            ("neq", r"([A-Za-z0-9_]+)\s*(?:!=|not\s+equal\s+to)\s*['\"]?([A-Za-z0-9_.-]+)['\"]?"),
            ("gte", r"([A-Za-z0-9_]+)\s*>=\s*(-?\d+(?:\.\d+)?)"),
            ("lte", r"([A-Za-z0-9_]+)\s*<=\s*(-?\d+(?:\.\d+)?)"),
            ("gt", r"([A-Za-z0-9_]+)\s*>\s*(-?\d+(?:\.\d+)?)"),
            ("lt", r"([A-Za-z0-9_]+)\s*<\s*(-?\d+(?:\.\d+)?)"),
            ("eq", r"(?:where\s+|keep\s+)?([A-Za-z0-9_]+)\s*(?:=|equals|is)\s*['\"]?([A-Za-z0-9_.-]+)['\"]?"),
        ]:
            m = re.search(pat, inst, flags=re.IGNORECASE)
            if m:
                c_cand, val = m.group(1), m.group(2)
                matched = next((c for c in cols if c.lower() == c_cand.lower()), None)
                if matched:
                    return matched, op_name, val
        return None

    @staticmethod
    def _extract_text_query(inst: str, filename: str) -> tuple[str | None, bool]:
        low = inst.lower()
        cs = ("case-sensitive" in low) and ("case-insensitive" not in low)
        m_q = re.findall(r"['\"]([^'\"]+)['\"]", inst)
        if len(m_q) == 1:
            return m_q[0], cs
        m_kw = re.search(r"\b(?:containing|mentioning|mention|matching|match|for)\s+([^\s,;]+)", inst)
        if m_kw:
            cand = m_kw.group(1).strip("'\".,")
            if (
                cand.lower() not in {"lines", "the", "word", "all", "this", "file", "counts", filename.lower()}
                and not cand.lower().endswith((".txt", ".md", ".csv", ".json"))
            ):
                return cand, cs
        return None, cs

    def run_task(self, request: TaskRequest, workspace_dir: Path) -> BaselineTrace:
        t0 = time.perf_counter()
        events: list[dict[str, Any]] = []
        timings = StageTimings()
        self._evt(events, t0, "task_received", task_id=request.task_id, baseline="b0_deterministic")

        u0 = time.perf_counter()
        tu = TaskUnderstanding.analyze(request)
        timings.understand_ms = (time.perf_counter() - u0) * 1000.0
        self._evt(events, t0, "metadata_inspected", valid=tu.valid_for_execution)

        if not tu.valid_for_execution:
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._evt(events, t0, "rejected_precheck", reason=tu.reason)
            return BaselineTrace(
                outcome=ExecutionOutcome(
                    status=TerminalStatus.REJECTED_APPROPRIATELY,
                    failure_category=tu.failure_category,
                    error_message=tu.reason,
                ),
                retrieval_route="b0_precheck_rejected",
                verification_outcome="rejected_precheck",
                compatibility_reason=tu.reason,
                timings=timings,
                events=events,
            )

        if tu.ambiguous_target:
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._evt(events, t0, "b0_clarify", reason=tu.ambiguity_reason)
            return BaselineTrace(
                outcome=ExecutionOutcome(
                    status=TerminalStatus.CLARIFIED,
                    failure_category=FailureCategory.AMBIGUOUS_REQUEST,
                    error_message=tu.ambiguity_reason,
                ),
                retrieval_route="b0_manual_rule_clarify",
                verification_outcome="clarified",
                compatibility_reason=tu.ambiguity_reason,
                timings=timings,
                events=events,
            )

        if tu.missing_entity_cues:
            msg = f"Missing entity {tu.missing_entity_cues} in {request.artifact.filename}"
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._evt(events, t0, "b0_reject_missing_entity", reason=msg)
            return BaselineTrace(
                outcome=ExecutionOutcome(
                    status=TerminalStatus.REJECTED_APPROPRIATELY,
                    failure_category=FailureCategory.COLUMN_NOT_FOUND
                    if request.artifact.kind == ArtifactKind.CSV
                    else FailureCategory.KEY_NOT_FOUND,
                    error_message=msg,
                ),
                retrieval_route="b0_manual_rule_reject",
                verification_outcome="rejected_missing_entity",
                compatibility_reason=msg,
                timings=timings,
                events=events,
            )

        plan, rule_name, fail_cat, fail_msg = self._route_manual_workflow(request, tu)
        if plan is None:
            timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
            self._evt(events, t0, "b0_unmatched", reason=fail_msg)
            return BaselineTrace(
                outcome=ExecutionOutcome(
                    status=TerminalStatus.FAILED_UNDERSTANDING,
                    failure_category=fail_cat,
                    error_message=fail_msg,
                ),
                retrieval_route="b0_unmatched",
                verification_outcome="failed_rule_match",
                compatibility_reason=fail_msg,
                timings=timings,
                events=events,
            )

        self._evt(events, t0, "b0_rule_matched", rule=rule_name)
        te0 = time.perf_counter()
        outcome = self.executor.execute(plan, request, workspace_dir)
        timings.exec_ms = (time.perf_counter() - te0) * 1000.0
        timings.e2e_ms = (time.perf_counter() - t0) * 1000.0
        self._evt(events, t0, "b0_executed", status=outcome.status.value)
        return BaselineTrace(
            outcome=outcome,
            plan=plan,
            initial_plan=plan,
            retrieval_route=f"b0_rule:{rule_name}",
            verification_outcome="validator_checked",
            timings=timings,
            events=events,
        )

    def _route_manual_workflow(
        self, request: TaskRequest, tu: Any
    ) -> tuple[ExecutionPlan | None, str, FailureCategory, str]:
        inst = request.instruction
        low = inst.lower()
        art = request.artifact
        cols = [c.name for c in art.columns]
        num_cols = {c.name for c in art.columns if c.inferred_type == "numeric"}
        mentioned = [c for _p, c in self._col_finder(inst, cols)]

        if art.kind == ArtifactKind.CSV:
            flt = self._extract_filter(inst, cols)
            steps: list[PlanStep] = [PlanStep(tool="read_csv", args={"file": art.filename})]
            used: set[str] = set()
            if flt is not None:
                f_col, f_op, f_val = flt
                steps.append(PlanStep(tool="filter_rows", args={"field": f_col, "op": f_op, "value": f_val}))
                used.add(f_col)

            # 1. Normalization workflow
            if "normalize" in low or "minmax" in low or "zscore" in low:
                method = "zscore" if "zscore" in low else "minmax"
                cands = [c for c in mentioned if c in num_cols and c not in used]
                if len(cands) == 1:
                    steps.append(PlanStep(tool="normalize_column", args={"field": cands[0], "method": method}))
                    steps.append(PlanStep(tool="first_record", args={}))
                    return ExecutionPlan(steps=steps), "csv_normalize_first", FailureCategory.NONE, ""

            # 2. Sort / top-k workflow
            if any(w in low for w in ("sort ", "sorted ", "rank ", "top ", "first record", "highest", "lowest", "coldest")) and (
                tu.explicit_sort_direction is not None or "sort " in low or "first record" in low or tu.explicit_k is not None
            ):
                by_hit = [c for c in mentioned if re.search(rf"\bby\s+{re.escape(c.lower())}(?![a-z0-9_])", low)]
                cands = by_hit or [c for c in mentioned if c in num_cols and c not in used] or [c for c in mentioned if c not in used]
                if len(cands) == 1:
                    col_by = cands[0]
                    is_num = ("lexical" not in low) and (col_by in num_cols)
                    desc = tu.explicit_sort_direction == "desc"
                    steps.append(PlanStep(tool="sort_rows", args={"by": col_by, "descending": desc, "numeric": is_num}))
                    if tu.explicit_k is not None and tu.explicit_output_shape != "record":
                        steps.append(PlanStep(tool="top_k", args={"k": tu.explicit_k}))
                        return ExecutionPlan(steps=steps), "csv_sort_top_k", FailureCategory.NONE, ""
                    steps.append(PlanStep(tool="first_record", args={}))
                    return ExecutionPlan(steps=steps), "csv_sort_first", FailureCategory.NONE, ""

            # 3. Grouped mapping aggregation
            gb = next(
                (c for c in cols if re.search(rf"\b(?:grouped\s+by|group\s+by|by|per)\s+{re.escape(c.lower())}(?![a-z0-9_])", low)),
                None,
            )
            if gb and len(tu.explicit_metric_cues) == 1:
                metric = tu.explicit_metric_cues[0]
                used.add(gb)
                pool = cols if metric == "count" else [c for c in cols if c in num_cols]
                val_cands = [c for c in mentioned if c in pool and c not in used]
                if len(val_cands) == 1:
                    steps.append(PlanStep(tool="group_aggregate", args={"group_by": gb, "value": val_cands[0], "metric": metric}))
                    if tu.explicit_output_shape == "mapping" or "mapping" in low or "dictionary" in low or " by " in low or " per " in low:
                        steps.append(PlanStep(tool="records_to_mapping", args={"key": gb, "value": metric}))
                    return ExecutionPlan(steps=steps), "csv_group_mapping", FailureCategory.NONE, ""

            # 4. Global scalar aggregation
            if len(tu.explicit_metric_cues) == 1:
                metric = tu.explicit_metric_cues[0]
                pool = cols if metric == "count" else [c for c in cols if c in num_cols]
                val_cands = [c for c in mentioned if c in pool and c not in used]
                if len(val_cands) == 1:
                    steps.append(PlanStep(tool="aggregate", args={"value": val_cands[0], "metric": metric}))
                    return ExecutionPlan(steps=steps), "csv_aggregate", FailureCategory.NONE, ""

            return None, "none", FailureCategory.UNSUPPORTED_OPERATION, "No manual B0 CSV workflow matched instruction parameters"

        if art.kind == ArtifactKind.JSON:
            kp = tu.explicit_json_paths[0] if len(tu.explicit_json_paths) == 1 else next(
                (k for k in art.json_top_keys if re.search(rf"(?<![a-z0-9_]){re.escape(k.lower())}(?![a-z0-9_])", low)),
                None,
            )
            if not kp:
                return None, "none", FailureCategory.KEY_NOT_FOUND, "B0 could not identify target JSON key path"

            gb = next(
                (tok for tok in re.findall(r"\b(?:grouped\s+by|group\s+by|by|per)\s+([A-Za-z_][A-Za-z0-9_]*)\b", low)),
                None,
            )
            if gb and len(tu.explicit_metric_cues) == 1:
                metric = tu.explicit_metric_cues[0]
                m_val = re.search(r"\b(?:sum|total|mean|average|median|min|max|count)\s+(?:of\s+)?([A-Za-z_][A-Za-z0-9_]*)\b", low)
                if m_val:
                    vcol = m_val.group(1)
                    steps = [
                        PlanStep(tool="read_json", args={"file": art.filename}),
                        PlanStep(tool="json_to_rows", args={"key_path": kp}),
                        PlanStep(tool="group_aggregate", args={"group_by": gb, "value": vcol, "metric": metric}),
                        PlanStep(tool="records_to_mapping", args={"key": gb, "value": metric}),
                    ]
                    return ExecutionPlan(steps=steps), "json_rows_group_mapping", FailureCategory.NONE, ""

            if len(tu.explicit_metric_cues) == 1 and "row" in low:
                metric = tu.explicit_metric_cues[0]
                m_val = re.search(r"\b(?:sum|total|mean|average|median|min|max|count)\s+(?:of\s+)?([A-Za-z_][A-Za-z0-9_]*)\b", low)
                if m_val:
                    steps = [
                        PlanStep(tool="read_json", args={"file": art.filename}),
                        PlanStep(tool="json_to_rows", args={"key_path": kp}),
                        PlanStep(tool="aggregate", args={"value": m_val.group(1), "metric": metric}),
                    ]
                    return ExecutionPlan(steps=steps), "json_rows_aggregate", FailureCategory.NONE, ""

            steps = [
                PlanStep(tool="read_json", args={"file": art.filename}),
                PlanStep(tool="extract_json_path", args={"path": kp}),
            ]
            return ExecutionPlan(steps=steps), "json_extract_path", FailureCategory.NONE, ""

        if art.kind in {ArtifactKind.TXT, ArtifactKind.MD}:
            if any(w in low for w in ("word", "character", "char count", "text stats", "statistics")):
                return ExecutionPlan(steps=[PlanStep(tool="read_text", args={"file": art.filename}), PlanStep(tool="text_stats", args={})]), "txt_stats", FailureCategory.NONE, ""
            if any(w in low for w in ("key-value", "key value", "key:value", "extract keys")):
                return ExecutionPlan(steps=[PlanStep(tool="read_text", args={"file": art.filename}), PlanStep(tool="extract_key_values", args={"delimiter": ":"})]), "txt_extract_kv", FailureCategory.NONE, ""
            query, cs = self._extract_text_query(inst, art.filename)
            if query:
                if any(w in low for w in ("how many", "count", "number of")) and "lines containing" not in low:
                    return ExecutionPlan(steps=[PlanStep(tool="read_text", args={"file": art.filename}), PlanStep(tool="count_matches", args={"query": query, "case_sensitive": cs})]), "txt_count", FailureCategory.NONE, ""
                return ExecutionPlan(steps=[PlanStep(tool="read_text", args={"file": art.filename}), PlanStep(tool="search_text", args={"query": query, "case_sensitive": cs})]), "txt_search", FailureCategory.NONE, ""

        return None, "none", FailureCategory.UNSUPPORTED_OPERATION, "No manual B0 workflow matched"
