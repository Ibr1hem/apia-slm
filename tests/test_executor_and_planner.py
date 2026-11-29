"""Tests for executor isolation/validation, StructuredPlanner repair, MockProvider, and Ollama HTTP adapter."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
import pytest

from apia.contracts import (
    ExecutionPlan,
    FailureCategory,
    InferenceConfig,
    InferenceOrigin,
    InferenceResponse,
    PlanStep,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import MockInferenceProvider, OllamaProvider
from apia.planner import StructuredPlanner
from apia.runtime import inspect_artifact


def _req(tmp_path: Path) -> TaskRequest:
    (tmp_path / "data.csv").write_text("col\n1\n2\n", encoding="utf-8")
    return TaskRequest(
        task_id="t_exec",
        instruction="Sum col",
        artifact=inspect_artifact(tmp_path, "data.csv", "t_exec"),
    )


def test_workspace_isolation_and_plan_limits(tmp_path: Path) -> None:
    req = _req(tmp_path)
    ex = DeterministicExecutor(max_steps=3)

    # Path traversal blocked
    bad_path = ExecutionPlan(steps=[PlanStep(tool="read_csv", args={"file": "../secret.csv"})])
    out = ex.execute(bad_path, req, tmp_path)
    assert out.status == TerminalStatus.FAILED_VALIDATION
    assert out.failure_category == FailureCategory.WORKSPACE_VIOLATION

    # Exceeding max_steps blocked
    too_long = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "data.csv"}),
            PlanStep(tool="select_columns", args={"columns": ["col"]}),
            PlanStep(tool="select_columns", args={"columns": ["col"]}),
            PlanStep(tool="aggregate", args={"value": "col", "metric": "sum"}),
        ]
    )
    out_len = ex.execute(too_long, req, tmp_path)
    assert out_len.status == TerminalStatus.FAILED_VALIDATION
    assert out_len.failure_category == FailureCategory.PLAN_LENGTH_EXCEEDED

    # Cooperative cancellation
    ev = threading.Event()
    ev.set()
    valid_plan = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "data.csv"}),
            PlanStep(tool="aggregate", args={"value": "col", "metric": "sum"}),
        ]
    )
    out_cancel = ex.execute(valid_plan, req, tmp_path, cancel_event=ev)
    assert out_cancel.status == TerminalStatus.CANCELLED


def test_planner_repair_and_mock_failure_modes(tmp_path: Path) -> None:
    req = _req(tmp_path)
    ex = DeterministicExecutor()
    cfg = InferenceConfig(model_tag="granite4.2:3b-q4_K_M")

    # 1. Invalid JSON followed by valid repaired plan
    mock_repair = MockInferenceProvider(
        responses=[
            InferenceResponse(
                origin=InferenceOrigin.MOCK,
                model_tag=cfg.model_tag,
                success=True,
                raw_text="not valid json",
                input_tokens=50,
                output_tokens=10,
            ),
            InferenceResponse(
                origin=InferenceOrigin.MOCK,
                model_tag=cfg.model_tag,
                success=True,
                raw_text=json.dumps(
                    {
                        "action": "execute",
                        "steps": [
                            {"tool": "read_csv", "args": {"file": "data.csv"}},
                            {"tool": "aggregate", "args": {"value": "col", "metric": "sum"}},
                        ],
                    }
                ),
                input_tokens=80,
                output_tokens=30,
            ),
        ]
    )
    planner = StructuredPlanner(mock_repair, ex.validator, max_repairs=1)
    summary = planner.plan(req, cfg)
    assert summary.plan is not None
    assert summary.planning_calls == 1
    assert summary.repair_calls == 1
    assert summary.total_input_tokens == 130
    assert summary.total_output_tokens == 40

    # 2. Failed repair (unknown tool twice)
    mock_bad_tool = MockInferenceProvider(
        responses=[
            InferenceResponse(
                origin=InferenceOrigin.MOCK,
                model_tag=cfg.model_tag,
                success=True,
                raw_text=json.dumps({"action": "execute", "steps": [{"tool": "exec_python", "args": {}}]}),
            ),
            InferenceResponse(
                origin=InferenceOrigin.MOCK,
                model_tag=cfg.model_tag,
                success=True,
                raw_text=json.dumps({"action": "execute", "steps": [{"tool": "exec_python", "args": {}}]}),
            ),
        ]
    )
    summary_bad = StructuredPlanner(mock_bad_tool, ex.validator, max_repairs=1).plan(req, cfg)
    assert summary_bad.plan is None
    assert summary_bad.failure_category == FailureCategory.UNKNOWN_TOOL


def test_ollama_provider_offline_mock_http() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "granite4.2:3b-q4_K_M",
                            "digest": "sha256:abc",
                            "size": 2244023965,
                            "details": {"parameter_size": "3.7B", "quantization_level": "Q4_K_M", "family": "granite"},
                        }
                    ]
                },
            )
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools", "thinking"],
                    "model_info": {
                        "general.architecture": "granite",
                        "general.parameter_count": 3659737600,
                        "granite.context_length": 131072,
                    },
                },
            )
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={"models": [{"name": "granite4.2:3b-q4_K_M", "size": 2400000000, "size_vram": 2400000000}]},
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            if body.get("think") is False and body["model"] == "lfm3:1.7b-q4_K_M":
                return httpx.Response(400, text="model does not support think option")
            return httpx.Response(
                200,
                json={
                    "model_digest": "sha256:abc",
                    "message": {"content": '{"action":"reject","steps":[],"reason":"ok"}'},
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                    "total_duration": 500_000_000,
                    "load_duration": 100_000_000,
                    "prompt_eval_duration": 150_000_000,
                    "eval_duration": 250_000_000,
                },
            )
        if request.url.path == "/api/embed":
            return httpx.Response(
                200,
                json={"embeddings": [[0.1, 0.2, 0.3]], "prompt_eval_count": 5, "total_duration": 20_000_000},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    prov = OllamaProvider(transport=transport)
    assert prov.health_check() == (True, "ok")

    models = prov.list_models(include_show=True)
    assert len(models) == 1
    assert models[0].exact_parameter_count == 3659737600
    assert models[0].is_approved is True

    residency = prov.get_residency()
    assert residency[0].size_vram_bytes == 2400000000

    # Normal chat generation records server durations separately from client wall time
    from apia.contracts import InferenceRequest

    resp = prov.generate(
        InferenceRequest(
            purpose="plan",
            config=InferenceConfig(model_tag="granite4.2:3b-q4_K_M", think=False),
            user_prompt="test",
        )
    )
    assert resp.success is True
    assert resp.origin == InferenceOrigin.REAL_OLLAMA
    assert resp.server_total_ms == pytest.approx(500.0)
    assert resp.server_load_ms == pytest.approx(100.0)
    assert resp.input_tokens == 100
    assert resp.output_tokens == 20

    # Unsupported think option is flagged explicitly, never silently ignored
    resp_unsup = prov.generate(
        InferenceRequest(
            purpose="plan",
            config=InferenceConfig(model_tag="lfm3:1.7b-q4_K_M", think=False),
            user_prompt="test",
        )
    )
    assert resp_unsup.success is False
    assert resp_unsup.error_category == FailureCategory.UNSUPPORTED_OPTION
    assert "think=False" in resp_unsup.unsupported_options

    # Unapproved model substitution blocked
    with pytest.raises(ValueError):
        prov.generate(
            InferenceRequest(
                purpose="plan",
                config=InferenceConfig(model_tag="qwen2.5-coder:7b-instruct"),
                user_prompt="test",
            )
        )

    emb = prov.embed("embeddinggemma-2:270m", "sum revenue")
    assert emb.success is True
    assert emb.embedding == [0.1, 0.2, 0.3]
