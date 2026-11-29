"""Deterministic and SLM-assisted parameter binding feeding shared CompatibilityVerifier."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from apia.contracts import (
    BindingMode,
    BindingResult,
    InferenceConfig,
    InferenceRequest,
    SkillIR,
    TaskRequest,
)
from apia.inference import InferenceProvider
from apia.verification import CompatibilityVerifier

SLM_BIND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "compatible": {"type": "boolean"},
        "ambiguous": {"type": "boolean"},
        "reason": {"type": ["string", "null"]},
        "bindings": {"type": "object"},
    },
    "required": ["compatible", "ambiguous", "bindings"],
    "additionalProperties": False,
}


class DeterministicBinder:
    """Lightweight schema-grounded parameter binder (never guesses on ambiguity)."""

    @staticmethod
    def _find_mentioned_columns(instruction: str, col_names: list[str]) -> list[tuple[int, str]]:
        low = instruction.lower()
        hits: list[tuple[int, str]] = []
        for col in col_names:
            m = re.search(rf"(?<![a-z0-9_]){re.escape(col.lower())}(?![a-z0-9_])", low)
            if m:
                hits.append((m.start(), col))
        hits.sort(key=lambda x: x[0])
        return hits

    def bind(self, request: TaskRequest, skill: SkillIR) -> BindingResult:
        t0 = time.perf_counter()
        inst = request.instruction
        low = inst.lower()
        cols = [c.name for c in request.artifact.columns]
        num_cols = [c.name for c in request.artifact.columns if c.inferred_type == "numeric"]
        bound: dict[str, Any] = {}
        unresolved: list[str] = []

        if "file" in skill.parameters:
            bound["file"] = request.artifact.filename

        mentioned_all = [c for _pos, c in self._find_mentioned_columns(inst, cols)]

        # 1. Bind filter_field & filter_value if required
        if "filter_field" in skill.parameters:
            f_op = skill.signature.operational_constraints.get("filter_op_locked", "eq")
            if f_op in {"eq", "neq"}:
                m_eq = re.search(
                    r"(?:where\s+)?([A-Za-z0-9_]+)\s*(?:=|equals|is)\s*['\"]?([A-Za-z0-9_.-]+)['\"]?",
                    inst,
                    flags=re.IGNORECASE,
                )
                if m_eq:
                    col_cand, val_cand = m_eq.group(1), m_eq.group(2)
                    matched_c = next((c for c in cols if c.lower() == col_cand.lower()), None)
                    if matched_c:
                        bound["filter_field"] = matched_c
                        bound["filter_value"] = val_cand
            elif f_op in {"gt", "lt", "gte", "lte"}:
                sym = {"gt": ">", "lt": "<", "gte": ">=", "lte": "<="}[f_op]
                m_cmp = re.search(
                    rf"([A-Za-z0-9_]+)\s*{re.escape(sym)}\s*(-?\d+(?:\.\d+)?)",
                    inst,
                )
                if m_cmp:
                    col_cand, val_cand = m_cmp.group(1), m_cmp.group(2)
                    matched_c = next((c for c in cols if c.lower() == col_cand.lower()), None)
                    if matched_c:
                        bound["filter_field"] = matched_c
                        bound["filter_value"] = val_cand

        # 2. Bind group_by if required (look for "by <col>" or "per <col>")
        if "group_by" in skill.parameters:
            for col in cols:
                if re.search(
                    rf"\b(?:by|per|grouped\s+by)\s+{re.escape(col.lower())}(?![a-z0-9_])",
                    low,
                ):
                    bound["group_by"] = col
                    break

        # 3. Bind value_col / sort_by / field
        used_cols = {v for k, v in bound.items() if k in {"filter_field", "group_by"}}
        remaining_mentioned = [c for c in mentioned_all if c not in used_cols]

        for slot_name in ("value_col", "sort_by", "field"):
            if slot_name not in skill.parameters:
                continue
            slot = skill.parameters[slot_name]
            pool = num_cols if slot.slot_type == "numeric_column_name" else cols
            cands = [c for c in remaining_mentioned if c in pool]
            if len(cands) == 1:
                bound[slot_name] = cands[0]
                remaining_mentioned.remove(cands[0])
            elif len(cands) > 1:
                # Special unambiguous cue for sort_by ("by <col>")
                if slot_name == "sort_by":
                    by_hit = [
                        c
                        for c in cands
                        if re.search(rf"\bby\s+{re.escape(c.lower())}(?![a-z0-9_])", low)
                    ]
                    if len(by_hit) == 1:
                        bound[slot_name] = by_hit[0]
                        continue
                # Ambiguous multiple columns -> refuse to guess
                return BindingResult(
                    success=False,
                    method=BindingMode.DETERMINISTIC,
                    compatible=True,
                    bound_params=bound,
                    unresolved_params=[slot_name],
                    ambiguous=True,
                    reason=f"Multiple candidate columns {cands} matched for {slot_name}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 4. Bind top_k
        if "k" in skill.parameters:
            m_k = re.search(r"\b(?:top|first)\s+(\d+)\b|\b(\d+)\s+(?:highest|lowest|top|largest|smallest)\b", low)
            if m_k:
                k_val = int(m_k.group(1) or m_k.group(2))
                if k_val >= 1:
                    bound["k"] = k_val

        # 5. Bind select_columns
        if "columns" in skill.parameters and len(remaining_mentioned) >= 1:
            bound["columns"] = list(dict.fromkeys(remaining_mentioned))

        # 6. Bind JSON paths (dot-path or top-level keys)
        for j_slot in ("key_path", "json_path"):
            if j_slot not in skill.parameters:
                continue
            m_dot = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+)\b", inst)
            dot_cands = [p for p in m_dot if not p.lower().endswith((".json", ".csv", ".txt", ".md"))]
            if len(dot_cands) == 1:
                bound[j_slot] = dot_cands[0]
            else:
                top_hits = [
                    k
                    for k in request.artifact.json_top_keys
                    if re.search(rf"(?<![a-z0-9_]){re.escape(k.lower())}(?![a-z0-9_])", low)
                ]
                if len(top_hits) == 1:
                    bound[j_slot] = top_hits[0]

        # 7. Bind text search/count query
        if "query" in skill.parameters:
            q_val: str | None = None
            m_quoted = re.findall(r"['\"]([^'\"]+)['\"]", inst)
            if len(m_quoted) == 1:
                q_val = m_quoted[0]
            else:
                m_kw = re.search(
                    r"\b(?:containing|mentioning|mention|matching|match|for)\s+([^\s,;]+)",
                    inst,
                )
                if m_kw:
                    cand_q = m_kw.group(1).strip("'\".,")
                    if (
                        cand_q.lower() not in {"lines", "the", "word", "all", "this", "file", "counts", request.artifact.filename.lower()}
                        and not cand_q.lower().endswith((".txt", ".md", ".csv", ".json"))
                    ):
                        q_val = cand_q
            if q_val:
                bound["query"] = q_val

        for pname, slot in skill.parameters.items():
            if slot.required and pname not in bound:
                unresolved.append(pname)

        ms = (time.perf_counter() - t0) * 1000.0
        if unresolved:
            return BindingResult(
                success=False,
                method=BindingMode.DETERMINISTIC,
                compatible=True,
                bound_params=bound,
                unresolved_params=unresolved,
                ambiguous=len(mentioned_all) == 0 and bool(skill.required_column_roles),
                reason=f"Unresolved required slots: {unresolved}",
                latency_ms=ms,
            )
        return BindingResult(
            success=True,
            method=BindingMode.DETERMINISTIC,
            compatible=True,
            bound_params=bound,
            latency_ms=ms,
        )


class SLMBinder:
    """Bounded SLM-assisted parameter binder using the evaluated model (no full plan synthesis)."""

    def __init__(self, provider: InferenceProvider) -> None:
        self.provider = provider

    def bind(
        self,
        request: TaskRequest,
        skill: SkillIR,
        config: InferenceConfig,
    ) -> BindingResult:
        t0 = time.perf_counter()
        bind_cfg = config.model_copy(update={"num_predict": min(config.num_predict, 160)})

        slots_desc = {
            k: {
                "type": v.slot_type,
                "required": v.required,
                "constraints": v.constraints,
            }
            for k, v in skill.parameters.items()
            if k != "file"
        }
        art_info = {
            "filename": request.artifact.filename,
            "kind": request.artifact.kind.value,
            "columns": [{"name": c.name, "type": c.inferred_type} for c in request.artifact.columns],
            "json_top_keys": request.artifact.json_top_keys,
        }
        sys_prompt = (
            "You extract ONLY parameter bindings for an existing verified procedure. "
            "Output ONLY JSON matching {compatible: bool, ambiguous: bool, reason: str|null, bindings: object}. "
            "Set compatible=false if the instruction requests a different operation/direction/metric or missing column. "
            "Set ambiguous=true and bindings={} if required target columns/parameters cannot be determined without guessing "
            "(for example, saying 'the numeric column' when multiple numeric columns exist in Artifact Metadata)."
        )
        user_prompt = (
            f"Procedure: {skill.description}\n"
            f"Locked Constraints: {json.dumps(skill.signature.operational_constraints)}\n"
            f"Parameter Slots to Bind: {json.dumps(slots_desc)}\n"
            f"Artifact Metadata: {json.dumps(art_info)}\n"
            f"User Instruction: {request.instruction}"
        )

        resp = self.provider.generate(
            InferenceRequest(
                purpose="bind",
                config=bind_cfg,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                json_schema=SLM_BIND_SCHEMA,
            )
        )
        ms = (time.perf_counter() - t0) * 1000.0
        if not resp.success:
            return BindingResult(
                success=False,
                method=BindingMode.SLM_ASSISTED,
                compatible=False,
                reason=resp.error_message or resp.error_category.value,
                inference_calls=1,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                latency_ms=ms,
                raw_response=resp.raw_text,
            )

        try:
            data = json.loads(resp.raw_text)
        except json.JSONDecodeError as exc:
            return BindingResult(
                success=False,
                method=BindingMode.SLM_ASSISTED,
                compatible=False,
                reason=f"Invalid SLM binding JSON: {exc}",
                inference_calls=1,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                latency_ms=ms,
                raw_response=resp.raw_text,
            )

        compatible = bool(data.get("compatible", False))
        ambiguous = bool(data.get("ambiguous", False))
        bindings = dict(data.get("bindings") or {})
        if "file" in skill.parameters:
            bindings["file"] = request.artifact.filename
        reason = str(data.get("reason") or "")

        unresolved = [
            k for k, v in skill.parameters.items() if v.required and k not in bindings
        ]
        ok = compatible and not ambiguous and not unresolved
        c_state = (
            "ambiguous_parameters"
            if ambiguous
            else ("verified_incompatible" if not compatible else ("insufficient_evidence" if unresolved else "verified_compatible"))
        )
        return BindingResult(
            success=ok,
            method=BindingMode.SLM_ASSISTED,
            compatible=compatible,
            compatibility_state=c_state,
            bound_params=bindings,
            unresolved_params=unresolved,
            ambiguous=ambiguous,
            reason=reason or (f"Unresolved: {unresolved}" if unresolved else "ok"),
            inference_calls=1,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=ms,
            raw_response=resp.raw_text,
        )


class ParameterBinder:
    """Unified parameter binder enforcing explicit compatibility states across deterministic, SLM, and hybrid modes."""

    def __init__(self, provider: InferenceProvider | None, compat: CompatibilityVerifier) -> None:
        self.det = DeterministicBinder()
        self.slm = SLMBinder(provider) if provider is not None else None
        self.compat = compat

    def bind_and_verify(
        self,
        request: TaskRequest,
        skill: SkillIR,
        mode: BindingMode,
        slm_config: InferenceConfig | None = None,
        skip_operational_compat: bool = False,
    ) -> tuple[BindingResult, Any]:
        """Bind parameters under configured mode, verifying full operational coverage before execution."""
        if not skip_operational_compat:
            cov_state, cov_val = self.compat.assess_operational_coverage(request, skill)
            if cov_state in {"verified_incompatible", "ambiguous_parameters", "unsupported_requirements"}:
                return (
                    BindingResult(
                        success=False,
                        method=mode,
                        compatible=False,
                        compatibility_state=cov_state,
                        ambiguous=(cov_state == "ambiguous_parameters"),
                        reason=cov_val.message,
                    ),
                    cov_val,
                )
        else:
            cov_state = "skipped_by_ablation"

        if mode == BindingMode.DETERMINISTIC:
            if cov_state == "insufficient_evidence":
                return (
                    BindingResult(
                        success=False,
                        method=BindingMode.DETERMINISTIC,
                        compatible=True,
                        compatibility_state="insufficient_evidence",
                        reason=cov_val.message,
                    ),
                    cov_val,
                )
            res = self.det.bind(request, skill)
            val = self.compat.check_bound(request, skill, res.bound_params) if res.success else None
            c_st = (
                "verified_compatible"
                if (res.success and val and val.valid)
                else ("ambiguous_parameters" if res.ambiguous else ("verified_incompatible" if val and not val.valid else "insufficient_evidence"))
            )
            return res.model_copy(update={"compatibility_state": c_st}), val

        if mode == BindingMode.SLM_ASSISTED:
            if self.slm is None or slm_config is None:
                raise RuntimeError("SLM_ASSISTED binding requires InferenceProvider and InferenceConfig")
            res = self.slm.bind(request, skill, slm_config)
            val = self.compat.check_bound(request, skill, res.bound_params) if res.success else None
            if res.success and val and not val.valid:
                res = res.model_copy(update={"compatibility_state": "verified_incompatible"})
            return res, val

        if mode == BindingMode.HYBRID:
            if cov_state == "verified_compatible":
                det_res = self.det.bind(request, skill)
                if det_res.success:
                    det_val = self.compat.check_bound(request, skill, det_res.bound_params)
                    if det_val.valid:
                        return det_res.model_copy(update={"compatibility_state": "verified_compatible"}), det_val
                if det_res.ambiguous and not det_res.unresolved_params:
                    return det_res.model_copy(update={"compatibility_state": "ambiguous_parameters"}), None
            # Escalate insufficient_evidence or deterministic uncertainty to bounded SLM verification
            if self.slm is None or slm_config is None:
                return (
                    BindingResult(
                        success=False,
                        method=BindingMode.HYBRID,
                        compatible=True,
                        compatibility_state=cov_state,
                        reason=cov_val.message or "Deterministic evidence insufficient and no SLM configured",
                    ),
                    cov_val,
                )
            slm_res = self.slm.bind(request, skill, slm_config)
            slm_val = self.compat.check_bound(request, skill, slm_res.bound_params) if slm_res.success else None
            if slm_res.success and slm_val and not slm_val.valid:
                slm_res = slm_res.model_copy(update={"compatibility_state": "verified_incompatible"})
            return slm_res, slm_val

        raise ValueError(f"Unsupported binding mode: {mode}")
