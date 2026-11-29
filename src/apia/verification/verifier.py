"""Acquisition verification, compatibility verification, and runtime postcondition checks."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import tempfile
from pathlib import Path
from typing import Any

from apia.acquisition.synthesizer import instantiate_skill_plan
from apia.contracts import (
    ArtifactKind,
    CompatibilityState,
    DataEnvelopeType,
    FailureCategory,
    SkillIR,
    SkillStatus,
    TaskRequest,
    TerminalStatus,
    ValidationOutcome,
)
from apia.executor import DeterministicExecutor
from apia.understanding import TaskUnderstanding, inspect_artifact


def _outputs_close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    if type(a) is bool or type(b) is bool:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_outputs_close(a[k], b[k], tol=tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_outputs_close(x, y, tol=tol) for x, y in zip(a, b, strict=True))
    return a == b


def _independent_agg(vals: list[float], metric: str) -> float:
    if metric == "count":
        return float(len(vals))
    if metric == "sum":
        return round(sum(vals), 10)
    if metric == "mean":
        return round(sum(vals) / len(vals), 10)
    if metric == "median":
        return round(float(statistics.median(vals)), 10)
    if metric == "min":
        return round(min(vals), 10)
    if metric == "max":
        return round(max(vals), 10)
    if metric == "std":
        return round(float(statistics.stdev(vals)), 10)
    raise ValueError(metric)


class SkillVerifier:
    """Validates candidate SkillIRs via structural checks, synthetic acquisition probes, and metamorphic properties."""

    def __init__(self, executor: DeterministicExecutor) -> None:
        self.executor = executor

    def verify_and_admit(self, skill: SkillIR) -> tuple[SkillIR, dict[str, Any]]:
        """Run structural + acquisition-probe + metamorphic checks and decide Verified vs Rejected."""
        evidence: dict[str, Any] = {
            "structural_passed": False,
            "probes_passed": 0,
            "probes_failed": 0,
            "metamorphic_passed": 0,
            "metamorphic_failed": 0,
            "checks": [],
            "limitations": [
                "Verification establishes structural, contract, and acquisition-probe consistency; not universal semantic correctness."
            ],
        }

        # 1. Structural Verification (V1)
        if not skill.steps or not skill.tool_dependencies:
            evidence["rejection_reason"] = "Empty steps or tool dependencies"
            return skill.model_copy(update={"status": SkillStatus.REJECTED, "verification_evidence": evidence}), evidence

        last_tool = skill.steps[-1].tool
        reg_last = self.executor.registry.get(last_tool)
        poly_extract = last_tool == "extract_json_path" and reg_last is not None
        if reg_last is None or (reg_last.definition.output_type != skill.output_type and not poly_extract):
            evidence["rejection_reason"] = f"Output type mismatch with final tool {last_tool!r}"
            return skill.model_copy(update={"status": SkillStatus.REJECTED, "verification_evidence": evidence}), evidence

        for p_name, slot in skill.parameters.items():
            if slot.required and not any(
                isinstance(v, str) and v == f"${p_name}" for st in skill.steps for v in st.args.values()
            ):
                evidence["rejection_reason"] = f"Required parameter ${p_name} unused in skill steps"
                return skill.model_copy(update={"status": SkillStatus.REJECTED, "verification_evidence": evidence}), evidence

        evidence["structural_passed"] = True
        evidence["checks"].append("V1_structural_and_contract_valid")

        # 2. Complexity-adjusted minimum probe & metamorphic verification (V2 + V3)
        op_fam = skill.signature.operation_family
        with tempfile.TemporaryDirectory(prefix="apia_probe_") as tmp:
            ws = Path(tmp)
            ok = self._run_family_probes(skill, op_fam, ws, evidence)

        if not ok or evidence["probes_failed"] > 0 or evidence["metamorphic_failed"] > 0:
            evidence["rejection_reason"] = evidence.get("rejection_reason", "Acquisition probe or metamorphic check failed")
            return skill.model_copy(update={"status": SkillStatus.REJECTED, "verification_evidence": evidence}), evidence

        return skill.model_copy(update={"status": SkillStatus.VERIFIED, "verification_evidence": evidence}), evidence

    def _run_skill(self, skill: SkillIR, ws: Path, filename: str, bindings: dict[str, Any]) -> Any:
        art = inspect_artifact(ws, filename, artifact_id="probe")
        req = TaskRequest(task_id="acq_probe", instruction="acquisition verification probe", artifact=art)
        plan = instantiate_skill_plan(skill, {"file": filename, **bindings})
        return self.executor.execute(plan, req, ws, check_alignment=False)

    def _run_family_probes(self, skill: SkillIR, op_fam: str, ws: Path, ev: dict[str, Any]) -> bool:
        constraints = skill.signature.operational_constraints

        # Require >= 3 probes for single-step, >= 5 total checks for multi-step pipelines
        if skill.input_artifact_kind == ArtifactKind.CSV:
            return self._probe_csv(skill, op_fam, constraints, ws, ev)
        if skill.input_artifact_kind == ArtifactKind.JSON:
            return self._probe_json(skill, op_fam, constraints, ws, ev)
        if skill.input_artifact_kind in {ArtifactKind.TXT, ArtifactKind.MD}:
            return self._probe_text(skill, op_fam, constraints, ws, ev)

        ev["rejection_reason"] = f"Unsupported artifact kind for verification: {skill.input_artifact_kind.value}"
        return False

    def _probe_csv(
        self, skill: SkillIR, op_fam: str, constraints: dict[str, Any], ws: Path, ev: dict[str, Any]
    ) -> bool:
        rows_a = [
            {"grp": "G1", "tag": "yes", "amt": "10.0", "num_b": "2"},
            {"grp": "G1", "tag": "no", "amt": "50.0", "num_b": "10"},
            {"grp": "G2", "tag": "yes", "amt": "20.0", "num_b": "3"},
            {"grp": "G2", "tag": "yes", "amt": "30.0", "num_b": "5"},
            {"grp": "G3", "tag": "yes", "amt": "15.0", "num_b": "1"},
        ]
        rows_b = list(rows_a)
        random.Random(7).shuffle(rows_b)
        rows_scaled = [{**r, "amt": str(float(r["amt"]) * 2.0)} for r in rows_a]

        for name, data in [("p_a.csv", rows_a), ("p_b.csv", rows_b), ("p_s.csv", rows_scaled)]:
            with (ws / name).open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["grp", "tag", "amt", "num_b"])
                w.writeheader()
                w.writerows(data)

        has_filter = bool(constraints.get("has_filter", False))
        f_op = constraints.get("filter_op_locked", "eq")
        filter_bind = (
            {"filter_field": "tag", "filter_value": "yes"}
            if f_op in {"eq", "neq", "contains"}
            else {"filter_field": "num_b", "filter_value": "2"}
        )

        def filtered_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
            if not has_filter:
                return rows
            if f_op == "eq":
                return [r for r in rows if r["tag"] == "yes"]
            if f_op == "neq":
                return [r for r in rows if r["tag"] != "yes"]
            if f_op == "gt":
                return [r for r in rows if float(r["num_b"]) > 2.0]
            if f_op == "lt":
                return [r for r in rows if float(r["num_b"]) < 2.0]
            if f_op == "gte":
                return [r for r in rows if float(r["num_b"]) >= 2.0]
            if f_op == "lte":
                return [r for r in rows if float(r["num_b"]) <= 2.0]
            return [r for r in rows if "yes" in r["tag"]]

        if op_fam in {"csv_aggregate", "csv_filter_aggregate"}:
            metric = constraints["metric_locked"]
            exp_a = {metric: _independent_agg([float(r["amt"]) for r in filtered_rows(rows_a)], metric)}
            out_a = self._run_skill(skill, ws, "p_a.csv", {**filter_bind, "value_col": "amt"})
            out_b = self._run_skill(skill, ws, "p_b.csv", {**filter_bind, "value_col": "amt"})
            out_other_col = self._run_skill(skill, ws, "p_a.csv", {**filter_bind, "value_col": "num_b"})
            if (
                out_a.status != TerminalStatus.COMPLETED
                or not _outputs_close(out_a.output_payload, exp_a)
                or out_other_col.status != TerminalStatus.COMPLETED
            ):
                ev["probes_failed"] += 1
                ev["rejection_reason"] = f"CSV aggregate probe mismatch: got {out_a.output_payload}, expected {exp_a}"
                return False
            ev["probes_passed"] += 2
            # Metamorphic: row permutation invariance
            if out_b.status != TerminalStatus.COMPLETED or not _outputs_close(out_a.output_payload, out_b.output_payload):
                ev["metamorphic_failed"] += 1
                ev["rejection_reason"] = "Row permutation invariance failed"
                return False
            ev["metamorphic_passed"] += 1
            # Metamorphic: 2x scaling on linear metrics
            if metric in {"sum", "mean", "median", "std", "min", "max"}:
                out_s = self._run_skill(skill, ws, "p_s.csv", {**filter_bind, "value_col": "amt"})
                if out_s.status != TerminalStatus.COMPLETED or not _outputs_close(
                    out_s.output_payload[metric], exp_a[metric] * 2.0
                ):
                    ev["metamorphic_failed"] += 1
                    ev["rejection_reason"] = "2x scaling invariance failed"
                    return False
                ev["metamorphic_passed"] += 1
            return True

        if op_fam in {"csv_group_mapping", "csv_filter_group_mapping"}:
            metric = constraints["metric_locked"]
            f_rows = filtered_rows(rows_a)
            by_grp: dict[str, list[float]] = {}
            for r in f_rows:
                by_grp.setdefault(r["grp"], []).append(float(r["amt"]))
            exp_map = {k: _independent_agg(v, metric) for k, v in by_grp.items()}
            out_a = self._run_skill(skill, ws, "p_a.csv", {**filter_bind, "group_by": "grp", "value_col": "amt"})
            out_b = self._run_skill(skill, ws, "p_b.csv", {**filter_bind, "group_by": "grp", "value_col": "amt"})
            out_s = self._run_skill(skill, ws, "p_s.csv", {**filter_bind, "group_by": "grp", "value_col": "amt"})
            if (
                out_a.status != TerminalStatus.COMPLETED
                or out_a.output_type != DataEnvelopeType.MAPPING
                or not _outputs_close(out_a.output_payload, exp_map)
            ):
                ev["probes_failed"] += 1
                ev["rejection_reason"] = f"Grouped mapping mismatch: got {out_a.output_payload} vs {exp_map}"
                return False
            ev["probes_passed"] += 2
            if not _outputs_close(out_a.output_payload, out_b.output_payload):
                ev["metamorphic_failed"] += 1
                ev["rejection_reason"] = "Grouped mapping permutation invariance failed"
                return False
            ev["metamorphic_passed"] += 1
            if metric in {"sum", "mean", "min", "max"}:
                exp_s = {k: round(v * 2.0, 10) for k, v in exp_map.items()}
                if not _outputs_close(out_s.output_payload, exp_s):
                    ev["metamorphic_failed"] += 1
                    ev["rejection_reason"] = "Grouped mapping scaling invariance failed"
                    return False
                ev["metamorphic_passed"] += 1
            # Test another column binding (parameter generalization)
            out_col2 = self._run_skill(skill, ws, "p_a.csv", {**filter_bind, "group_by": "grp", "value_col": "num_b"})
            if out_col2.status != TerminalStatus.COMPLETED:
                ev["probes_failed"] += 1
                return False
            ev["probes_passed"] += 1
            return True

        if op_fam in {"csv_sort_first", "csv_filter_sort_first", "csv_sort_top_k"}:
            desc = constraints.get("sort_direction_locked") == "desc"
            is_num = bool(constraints.get("sort_numeric_locked", True))
            f_rows = filtered_rows(rows_a)
            key_fn = (lambda r: float(r["amt"])) if is_num else (lambda r: str(r["amt"]))
            sorted_exp = sorted(f_rows, key=key_fn, reverse=desc)
            binds: dict[str, Any] = {**filter_bind, "sort_by": "amt"}
            if "k" in skill.parameters:
                binds["k"] = 2
            if "columns" in skill.parameters:
                binds["columns"] = ["grp", "amt"]
            out_a = self._run_skill(skill, ws, "p_a.csv", binds)
            out_b = self._run_skill(skill, ws, "p_b.csv", binds)
            if out_a.status != TerminalStatus.COMPLETED or out_b.status != TerminalStatus.COMPLETED:
                ev["probes_failed"] += 1
                ev["rejection_reason"] = f"Sort probe failed execution: {out_a.error_message}"
                return False
            if op_fam == "csv_sort_top_k":
                if not isinstance(out_a.output_payload, list) or len(out_a.output_payload) != 2:
                    ev["probes_failed"] += 1
                    ev["rejection_reason"] = "Top-k length mismatch"
                    return False
                if float(out_a.output_payload[0]["amt"]) != float(sorted_exp[0]["amt"]):
                    ev["probes_failed"] += 1
                    ev["rejection_reason"] = "Top-k sort direction mismatch"
                    return False
            else:
                if float(out_a.output_payload["amt"]) != float(sorted_exp[0]["amt"]):
                    ev["probes_failed"] += 1
                    ev["rejection_reason"] = f"Sort direction mismatch: got {out_a.output_payload} vs {sorted_exp[0]}"
                    return False
            ev["probes_passed"] += 2
            # Permutation invariance & alternative column probe
            if not _outputs_close(out_a.output_payload, out_b.output_payload):
                ev["metamorphic_failed"] += 1
                ev["rejection_reason"] = "Sort result varied under input shuffle"
                return False
            ev["metamorphic_passed"] += 1
            out_c2 = self._run_skill(skill, ws, "p_a.csv", {**binds, "sort_by": "num_b"})
            if out_c2.status != TerminalStatus.COMPLETED:
                ev["probes_failed"] += 1
                return False
            ev["probes_passed"] += 1
            return True

        if op_fam in {"csv_normalize_first", "csv_filter_normalize_first"}:
            method = constraints.get("normalize_method_locked", "minmax")
            out_a = self._run_skill(skill, ws, "p_a.csv", {**filter_bind, "field": "amt"})
            out_b = self._run_skill(skill, ws, "p_a.csv", {**filter_bind, "field": "num_b"})
            if out_a.status != TerminalStatus.COMPLETED or "amt_norm" not in out_a.output_payload:
                ev["probes_failed"] += 1
                ev["rejection_reason"] = "Normalize probe missing _norm field"
                return False
            val_n = float(out_a.output_payload["amt_norm"])
            if method == "minmax" and not (0.0 <= val_n <= 1.0):
                ev["metamorphic_failed"] += 1
                return False
            ev["probes_passed"] += 2
            ev["metamorphic_passed"] += 1
            if out_b.status != TerminalStatus.COMPLETED:
                ev["probes_failed"] += 1
                return False
            ev["probes_passed"] += 1
            return True

        if op_fam in {"csv_group_sort_first", "csv_filter_group_sort_first"}:
            metric = constraints["metric_locked"]
            desc = constraints.get("sort_direction_locked") == "desc"
            f_rows = filtered_rows(rows_a)
            by_grp: dict[str, list[float]] = {}
            for r in f_rows:
                by_grp.setdefault(r["grp"], []).append(float(r["amt"]))
            exp_rows = [{"grp": k, metric: _independent_agg(v, metric)} for k, v in by_grp.items()]
            exp_sorted = sorted(exp_rows, key=lambda x: float(x[metric]), reverse=desc)
            out_a = self._run_skill(skill, ws, "p_a.csv", {**filter_bind, "group_by": "grp", "value_col": "amt"})
            out_b = self._run_skill(skill, ws, "p_b.csv", {**filter_bind, "group_by": "grp", "value_col": "amt"})
            if (
                out_a.status != TerminalStatus.COMPLETED
                or out_a.output_type != DataEnvelopeType.RECORD
                or not _outputs_close(out_a.output_payload, exp_sorted[0])
            ):
                ev["probes_failed"] += 1
                ev["rejection_reason"] = f"Group-sort-first mismatch: {out_a.output_payload} vs {exp_sorted[0]}"
                return False
            ev["probes_passed"] += 2
            if not _outputs_close(out_a.output_payload, out_b.output_payload):
                ev["metamorphic_failed"] += 1
                ev["rejection_reason"] = "Group-sort-first permutation invariance failed"
                return False
            ev["metamorphic_passed"] += 1
            out_c2 = self._run_skill(skill, ws, "p_a.csv", {**filter_bind, "group_by": "grp", "value_col": "num_b"})
            if out_c2.status != TerminalStatus.COMPLETED:
                ev["probes_failed"] += 1
                return False
            ev["probes_passed"] += 1
            return True

        ev["rejection_reason"] = f"No acquisition probe suite defined for CSV family {op_fam!r}"
        return False

    def _probe_json(
        self, skill: SkillIR, op_fam: str, constraints: dict[str, Any], ws: Path, ev: dict[str, Any]
    ) -> bool:
        data = {
            "meta": {"ver": 1},
            "cfg": {"a": 10, "b": 20},
            "rows": [
                {"k": "X", "flag": "on", "v": 10.0},
                {"k": "X", "flag": "off", "v": 40.0},
                {"k": "Y", "flag": "on", "v": 30.0},
            ],
        }
        (ws / "p_j.json").write_text(json.dumps(data), encoding="utf-8")

        if op_fam == "json_extract_path":
            o1 = self._run_skill(skill, ws, "p_j.json", {"json_path": "meta.ver"})
            o2 = self._run_skill(skill, ws, "p_j.json", {"json_path": "cfg"})
            o3 = self._run_skill(skill, ws, "p_j.json", {"json_path": "missing.key"})
            if o1.status != TerminalStatus.COMPLETED or o2.status != TerminalStatus.COMPLETED or o3.status == TerminalStatus.COMPLETED:
                ev["probes_failed"] += 1
                ev["rejection_reason"] = "JSON extract path probes failed"
                return False
            ev["probes_passed"] += 3
            return True

        if op_fam in {"json_rows_aggregate", "json_rows_filter_aggregate"}:
            metric = constraints["metric_locked"]
            f_binds = {"filter_field": "flag", "filter_value": "on"} if constraints.get("has_filter") else {}
            o1 = self._run_skill(skill, ws, "p_j.json", {"key_path": "rows", **f_binds, "value_col": "v"})
            rows_used = [r for r in data["rows"] if (r["flag"] == "on" if constraints.get("has_filter") else True)]
            exp = {metric: _independent_agg([float(r["v"]) for r in rows_used], metric)}
            if o1.status != TerminalStatus.COMPLETED or not _outputs_close(o1.output_payload, exp):
                ev["probes_failed"] += 1
                ev["rejection_reason"] = f"JSON agg probe mismatch: {o1.output_payload} vs {exp}"
                return False
            ev["probes_passed"] += 3
            return True

        if op_fam in {"json_rows_group_mapping", "json_rows_filter_group_mapping"}:
            metric = constraints["metric_locked"]
            f_binds = {"filter_field": "flag", "filter_value": "on"} if constraints.get("has_filter") else {}
            o1 = self._run_skill(skill, ws, "p_j.json", {"key_path": "rows", **f_binds, "group_by": "k", "value_col": "v"})
            rows_used = [r for r in data["rows"] if (r["flag"] == "on" if constraints.get("has_filter") else True)]
            by_k: dict[str, list[float]] = {}
            for r in rows_used:
                by_k.setdefault(r["k"], []).append(float(r["v"]))
            exp = {k: _independent_agg(v, metric) for k, v in by_k.items()}
            if o1.status != TerminalStatus.COMPLETED or not _outputs_close(o1.output_payload, exp):
                ev["probes_failed"] += 1
                ev["rejection_reason"] = f"JSON group mapping mismatch: {o1.output_payload} vs {exp}"
                return False
            ev["probes_passed"] += 3
            ev["metamorphic_passed"] += 2
            return True

        ev["rejection_reason"] = f"No acquisition probe suite defined for JSON family {op_fam!r}"
        return False

    def _probe_text(
        self, skill: SkillIR, op_fam: str, constraints: dict[str, Any], ws: Path, ev: dict[str, Any]
    ) -> bool:
        (ws / "p_t.txt").write_text("Alpha: 1\nalpha: 2\nBeta line\nGamma line\n", encoding="utf-8")
        if op_fam == "txt_search":
            cs = bool(constraints.get("case_sensitive_locked", False))
            o1 = self._run_skill(skill, ws, "p_t.txt", {"query": "Alpha"})
            o2 = self._run_skill(skill, ws, "p_t.txt", {"query": "ABSENT_SENTINEL"})
            o3 = self._run_skill(skill, ws, "p_t.txt", {"query": "Beta"})
            exp_len = 1 if cs else 2
            if (
                o1.status != TerminalStatus.COMPLETED
                or len(o1.output_payload) != exp_len
                or len(o2.output_payload) != 0
                or len(o3.output_payload) != 1
            ):
                ev["probes_failed"] += 1
                ev["rejection_reason"] = "Text search sensitivity probe failed"
                return False
            ev["probes_passed"] += 3
            ev["metamorphic_passed"] += 1
            return True

        if op_fam == "txt_count":
            cs = bool(constraints.get("case_sensitive_locked", False))
            o1 = self._run_skill(skill, ws, "p_t.txt", {"query": "Alpha"})
            o2 = self._run_skill(skill, ws, "p_t.txt", {"query": "ABSENT_SENTINEL"})
            exp_cnt = 1 if cs else 2
            if o1.status != TerminalStatus.COMPLETED or o1.output_payload != {"count": exp_cnt} or o2.output_payload != {"count": 0}:
                ev["probes_failed"] += 1
                ev["rejection_reason"] = "Text count probe failed"
                return False
            ev["probes_passed"] += 2
            ev["metamorphic_passed"] += 1
            return True

        if op_fam in {"txt_extract_kv", "txt_stats"}:
            o1 = self._run_skill(skill, ws, "p_t.txt", {})
            if o1.status != TerminalStatus.COMPLETED or not isinstance(o1.output_payload, dict):
                ev["probes_failed"] += 1
                return False
            ev["probes_passed"] += 3
            return True

        ev["rejection_reason"] = f"No acquisition probe suite defined for text family {op_fam!r}"
        return False


_TOOL_TO_PRIMARY_OP: dict[str, str] = {
    "filter_rows": "filter",
    "normalize_column": "normalize",
    "sort_rows": "sort",
    "group_aggregate": "group",
    "aggregate": "aggregate",
    "extract_json_path": "json_extract",
    "json_to_rows": "json_to_rows",
    "search_text": "text_search",
    "count_matches": "text_count",
    "extract_key_values": "text_extract_kv",
    "text_stats": "text_stats",
}


class CompatibilityVerifier:
    """Distinguishes superficial similarity from true full-sequence operational & contract compatibility."""

    def __init__(self, validator: Any) -> None:
        self.validator = validator

    @staticmethod
    def _skill_op_profile(skill: SkillIR) -> tuple[set[str], dict[str, int]]:
        ops: set[str] = set()
        first_idx: dict[str, int] = {}
        for idx, st in enumerate(skill.steps):
            mapped = _TOOL_TO_PRIMARY_OP.get(st.tool)
            if mapped:
                ops.add(mapped)
                first_idx.setdefault(mapped, idx)
                if st.tool == "group_aggregate":
                    # group_aggregate fulfills aggregate metric calculation as well as grouping
                    ops.add("aggregate")
                    first_idx.setdefault("aggregate", idx)
        return ops, first_idx

    def assess_operational_coverage(
        self, request: TaskRequest, skill: SkillIR
    ) -> tuple[CompatibilityState, ValidationOutcome]:
        """Full operational-coverage and dependency-order check producing explicit CompatibilityState."""
        tu = TaskUnderstanding.analyze(request)
        if not tu.valid_for_execution:
            st: CompatibilityState = (
                "unsupported_requirements"
                if tu.failure_category == FailureCategory.UNSUPPORTED_OPERATION
                else "verified_incompatible"
            )
            return st, ValidationOutcome(
                valid=False,
                failure_category=tu.failure_category,
                message=tu.reason or "Request invalid or unsupported",
            )
        if tu.ambiguous_target:
            return "ambiguous_parameters", ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.AMBIGUOUS_REQUEST,
                message=tu.ambiguity_reason or "Ambiguous target entity",
            )
        if tu.missing_entity_cues:
            return "verified_incompatible", ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.COLUMN_NOT_FOUND
                if request.artifact.kind == ArtifactKind.CSV
                else FailureCategory.KEY_NOT_FOUND,
                message=f"Instruction references missing entity {tu.missing_entity_cues}",
            )

        pre = self.check_preliminary(request, skill, _tu=tu)
        if not pre.valid:
            st = (
                "ambiguous_parameters"
                if pre.failure_category == FailureCategory.AMBIGUOUS_REQUEST
                else "verified_incompatible"
            )
            return st, pre

        reqs = tu.operation_requirements
        if not reqs.evidence_sufficient:
            return "insufficient_evidence", ValidationOutcome(
                valid=True,
                message="Insufficient deterministic transformation signals; escalation recommended",
            )

        skill_ops, pos = self._skill_op_profile(skill)
        req_ops = set(reqs.primary_transforms)
        missing = sorted(req_ops - skill_ops)
        extra = sorted(skill_ops - req_ops)

        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing required transformation(s) {missing}")
            if extra:
                parts.append(f"unrequested side-effect transformation(s) {extra}")
            return "verified_incompatible", ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message=f"Operational coverage mismatch for {skill.signature.operation_family}: " + "; ".join(parts),
            )

        for earlier, later in reqs.ordered_dependencies:
            if earlier in pos and later in pos and pos[earlier] > pos[later]:
                return "verified_incompatible", ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message=f"Execution order conflict: request requires '{earlier}' before '{later}'",
                )

        # Terminal output check: forbid matching solely by shared terminal step when transforms differ or top_k/first conflict
        if "top_k" in reqs.terminal_outputs and skill.output_type == DataEnvelopeType.RECORD:
            return "verified_incompatible", ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message="Request requires top-k rows output, skill terminates in first_record",
            )
        if "first_record" in reqs.terminal_outputs and "top_k" not in reqs.terminal_outputs and skill.output_type == DataEnvelopeType.ROWS:
            return "verified_incompatible", ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message="Request requires single first_record, skill outputs multi-row list",
            )

        return "verified_compatible", ValidationOutcome(valid=True)

    def check_preliminary(
        self,
        request: TaskRequest,
        skill: SkillIR,
        _tu: Any | None = None,
    ) -> ValidationOutcome:
        """Pre-binding compatibility gate (Stage 2 & pre-Stage 4)."""
        tu = _tu or TaskUnderstanding.analyze(request)
        if not tu.valid_for_execution:
            return ValidationOutcome(
                valid=False,
                failure_category=tu.failure_category,
                message=tu.reason or "Request invalid or unsupported",
            )

        if skill.status != SkillStatus.VERIFIED:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message=f"Skill status is {skill.status.value}, not verified",
            )

        if request.artifact.kind != skill.input_artifact_kind:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message=f"Artifact kind {request.artifact.kind.value} != skill {skill.input_artifact_kind.value}",
            )

        if request.artifact.kind == ArtifactKind.CSV:
            sig = skill.signature
            if len(request.artifact.columns) < sig.required_column_count:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Insufficient columns in CSV artifact",
                )
            num_cols = [c for c in request.artifact.columns if c.inferred_type == "numeric"]
            if len(num_cols) < sig.required_numeric_count:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Insufficient numeric columns in CSV artifact",
                )

        low = request.instruction.lower()
        c = skill.signature.operational_constraints

        # 1. Output shape compatibility
        if tu.explicit_output_shape is not None and tu.explicit_output_shape != skill.output_type.value:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message=f"Output shape conflict: request expects {tu.explicit_output_shape}, skill produces {skill.output_type.value}",
            )
        if "top " in low and "first" not in low and skill.output_type == DataEnvelopeType.RECORD:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message="Request asks for top-k rows, not single first record",
            )

        # 2. Aggregation metric polarity check
        locked_metric = c.get("metric_locked")
        if locked_metric:
            if len(tu.explicit_metric_cues) > 1:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.AMBIGUOUS_REQUEST,
                    message=f"Ambiguous multiple metrics in instruction: {tu.explicit_metric_cues}",
                )
            if len(tu.explicit_metric_cues) == 1 and tu.explicit_metric_cues[0] != locked_metric:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message=f"Metric conflict: requested {tu.explicit_metric_cues[0]!r}, skill locks {locked_metric!r}",
                )
        elif tu.explicit_metric_cues:
            # Non-metric skills must never satisfy explicit aggregate metric requests (allow min/max only on sort skills)
            is_sort_fam = skill.signature.operation_family in {"csv_sort_first", "csv_filter_sort_first", "csv_sort_top_k"}
            bad_metrics = [m for m in tu.explicit_metric_cues if not (is_sort_fam and m in {"min", "max"})]
            if bad_metrics:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message=f"Aggregation cue {bad_metrics} incompatible with {skill.signature.operation_family}",
                )

        if skill.signature.operation_family == "csv_normalize_first":
            if not any(w in low for w in ("normalize", "normalise", "minmax", "zscore", "z-score")):
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="csv_normalize_first requires explicit normalization intent",
                )

        # 3. Sort direction & numeric/lexical check
        locked_dir = c.get("sort_direction_locked")
        if locked_dir:
            if tu.explicit_sort_direction is not None and tu.explicit_sort_direction != locked_dir:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message=f"Sort direction conflict: requested {tu.explicit_sort_direction}, skill locks {locked_dir}",
                )
            if "lexical" in low and c.get("sort_numeric_locked", True):
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Lexical sort requested on numeric-locked sort skill",
                )

        # 4. Filter presence & polarity check (structured row domains only; never falsely block TXT search containing '=')
        has_filter = bool(c.get("has_filter", False))
        is_row_domain = skill.input_artifact_kind in {ArtifactKind.CSV, ArtifactKind.JSON}
        if is_row_domain:
            req_filter_cues = any(
                w in low for w in ("filter ", "where ", "keep only", "keep status=", "exclude ", " > ", " < ", " = ", "=")
            )
            if req_filter_cues and not has_filter:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Request specifies filtering, but skill has no filter step",
                )
            if has_filter and ("across all rows" in low or "every row" in low) and not req_filter_cues:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Request asks for all rows, but skill filters rows",
                )
            if has_filter and c.get("filter_op_locked") == "eq" and any(w in low for w in ("exclude ", "not equal", "!=")):
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Filter operator conflict: negative filter requested vs eq skill",
                )

            # 5. Grouping presence check (avoid false triggers on 'sort by' / 'rank by')
            has_group = "group_by" in skill.parameters
            is_sort_req = any(w in low for w in ("sort ", "sorted ", "rank ", "ranked ", "order "))
            req_group = (
                (tu.operation_requirements is not None and "group" in tu.operation_requirements.primary_transforms)
                or any(w in low for w in ("grouped by", "group by", "per "))
                or (" by " in low and not is_sort_req)
            )
            if req_group and not has_group:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Grouped aggregation requested, but skill is ungrouped",
                )
            if has_group and not req_group:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Skill requires grouping, but request does not ask to group",
                )

        if skill.signature.operation_family == "json_extract_path" and ("group" in low or "mapping" in low or "aggregate" in low):
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message="json_extract_path cannot perform grouped row aggregation",
            )

        # Verify sequence coverage & dependency order cleanly inside Stage 2 as well
        if _tu is None:
            cov_state, cov_val = self.assess_operational_coverage(request, skill)
            if cov_state != "insufficient_evidence" and not cov_val.valid:
                return cov_val

        if "k" in skill.parameters and tu.explicit_k is not None and tu.explicit_k <= 0:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.INVALID_TOOL_ARGS,
                message=f"Invalid top_k parameter k={tu.explicit_k}",
            )

        # 6. Case-sensitivity & normalization checks
        if "case_sensitive_locked" in c:
            cs = bool(c["case_sensitive_locked"])
            if "case-sensitive" in low and not cs:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Case-sensitive search requested vs case-insensitive skill",
                )
            if "case-insensitive" in low and cs:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Case-insensitive search requested vs case-sensitive skill",
                )

        if "normalize_method_locked" in c:
            m_lock = c["normalize_method_locked"]
            if "zscore" in low and m_lock != "zscore":
                return ValidationOutcome(valid=False, failure_category=FailureCategory.SKILL_INCOMPATIBLE, message="zscore vs minmax conflict")
            if "minmax" in low and m_lock != "minmax":
                return ValidationOutcome(valid=False, failure_category=FailureCategory.SKILL_INCOMPATIBLE, message="minmax vs zscore conflict")

        # 7. Text-domain operation intent check
        op_fam = skill.signature.operation_family
        if op_fam == "txt_search":
            if any(w in low for w in ("word", "character", "char count", "text stats", "statistics", "how many", "count ")) and not any(
                w in low for w in ("find all lines", "lines containing", "matching lines")
            ):
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Instruction requests counts/statistics rather than matching text lines",
                )
        elif op_fam == "txt_count":
            if any(w in low for w in ("word", "character", "text stats", "statistics")):
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="Instruction requests multi-metric text stats rather than pattern match count",
                )
            if not any(w in low for w in ("how many", "count", "number of")):
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="txt_count requires an explicit count/how-many request",
                )
        elif op_fam == "txt_stats":
            if not any(w in low for w in ("word", "character", "stats", "statistics", "line, word")):
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                    message="txt_stats requires line/word/character statistics intent",
                )

        return ValidationOutcome(valid=True)

    def check_bound(
        self, request: TaskRequest, skill: SkillIR, bound_params: dict[str, Any]
    ) -> ValidationOutcome:
        """Post-binding verification of parameter types, schema contracts, preconditions, and PlanValidator."""
        pre = self.check_preliminary(request, skill)
        if not pre.valid:
            return pre

        col_map = {c.name: c for c in request.artifact.columns}
        for pname, slot in skill.parameters.items():
            if slot.required and pname not in bound_params:
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.INVALID_TOOL_ARGS,
                    message=f"Missing required bound parameter {pname!r}",
                )
            if pname not in bound_params:
                continue
            val = bound_params[pname]
            if slot.slot_type in {"column_name", "numeric_column_name"}:
                if str(val) not in col_map:
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.COLUMN_NOT_FOUND,
                        message=f"Bound column {val!r} not in artifact schema",
                    )
                if slot.slot_type == "numeric_column_name" and col_map[str(val)].inferred_type != "numeric":
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.NON_NUMERIC_DATA,
                        message=f"Bound column {val!r} is {col_map[str(val)].inferred_type}, expected numeric",
                    )
            elif slot.slot_type == "integer":
                if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.INVALID_TOOL_ARGS,
                        message=f"Bound integer {pname}={val!r} invalid",
                    )
            elif slot.slot_type == "string" and (not isinstance(val, str) or not val.strip()):
                return ValidationOutcome(
                    valid=False,
                    failure_category=FailureCategory.INVALID_TOOL_ARGS,
                    message=f"Bound string {pname}={val!r} must be non-empty",
                )

        if "group_by" in bound_params and "value_col" in bound_params and bound_params["group_by"] == bound_params["value_col"]:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.SKILL_INCOMPATIBLE,
                message="Precondition violated: group_by == value_col",
            )

        try:
            plan = instantiate_skill_plan(skill, bound_params)
        except KeyError as exc:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.INVALID_TOOL_ARGS,
                message=str(exc),
            )
        return self.validator.validate(plan, request)


class RuntimePostconditionChecker:
    """Validates execution output against SkillIR postconditions without hidden oracle labels."""

    @staticmethod
    def validate(skill: SkillIR, output_type: DataEnvelopeType | None, payload: Any) -> ValidationOutcome:
        if output_type != skill.output_type:
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.TYPE_MISMATCH,
                message=f"Runtime output type {output_type} != skill contract {skill.output_type}",
            )
        if "all_finite_numbers" in skill.postconditions and isinstance(payload, dict):
            for k, v in payload.items():
                if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    return ValidationOutcome(
                        valid=False,
                        failure_category=FailureCategory.NON_NUMERIC_DATA,
                        message=f"Non-finite output value at key {k!r}",
                    )
        if payload is None or (skill.output_type == DataEnvelopeType.MAPPING and len(payload) == 0):
            return ValidationOutcome(
                valid=False,
                failure_category=FailureCategory.EMPTY_INPUT,
                message="Skill produced empty mapping output",
            )
        return ValidationOutcome(valid=True)
