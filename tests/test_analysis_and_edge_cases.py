"""Tests for analysis zero-denominator handling, Ollama HTTP failure modes, and runner strictness."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from analysis import summarize_run
from apia.contracts import (
    AttemptRecord,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    FailureCategory,
    InferenceConfig,
    InferenceOrigin,
    InferenceRequest,
    ScoringRecord,
    StageTimings,
    TerminalStatus,
)
from apia.inference import OllamaProvider
from experiments import ExperimentRunner


def test_analysis_zero_denominator_and_missing_energy(tmp_path: Path) -> None:
    run_dir = tmp_path / "zero_run"
    run_dir.mkdir()
    now = datetime.now(UTC)
    rec = AttemptRecord(
        experiment_id="e1",
        run_id="r1",
        attempt_id="a1",
        task_id="t1",
        task_family="csv",
        task_category="novel_supported",
        model_tag="granite4.2:3b-q4_K_M",
        mode=ExperimentalMode.B1_FRESH,
        regime=ExecutionRegime.NONE,
        inference_origin=InferenceOrigin.MOCK,
        seed=42,
        config_checksum="c",
        benchmark_checksum="b",
        source_revision="0",
        start_utc=now,
        end_utc=now,
        terminal_status=TerminalStatus.FAILED_VALIDATION,
        failure_category=FailureCategory.INVALID_JSON,
        scoring=ScoringRecord(scored=True, correct=False),
        timings=StageTimings(e2e_ms=10.0),
    )
    (run_dir / "RAW_RUNS.jsonl").write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    (run_dir / "BLOCK_RESOURCES.jsonl").write_text(
        '{"block_id":"b0","resources":{"energy":{"gross_gpu_energy_j":12.0,"baseline_adjusted_gpu_energy_j":4.0}}}\n',
        encoding="utf-8",
    )

    summary = summarize_run(run_dir)
    assert summary["supported_tasks_correct"] == 0
    assert summary["correctness_normalized_efficiency"]["gross_gpu_j_per_correct_task"] is None
    assert summary["correctness_normalized_efficiency"]["gross_gpu_j_note"] == "zero_denominator"
    assert summary["correctness_normalized_efficiency"]["cpu_s_note"] == "missing_numerator"


def test_ollama_timeout_and_404() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/embed":
            return httpx.Response(404, text="not found")
        raise httpx.ReadTimeout("timed out", request=req)

    prov = OllamaProvider(transport=httpx.MockTransport(handler))
    r_chat = prov.generate(
        InferenceRequest(
            purpose="plan",
            config=InferenceConfig(model_tag="qwen3.5:2b-q4_K_M", timeout_seconds=1.0),
            user_prompt="hi",
        )
    )
    assert r_chat.success is False
    assert r_chat.error_category == FailureCategory.MODEL_TIMEOUT

    r_emb = prov.embed("embeddinggemma-2:270m", "hello")
    assert r_emb.success is False
    assert r_emb.error_category == FailureCategory.MODEL_UNAVAILABLE


def test_runner_requires_cache_for_memory_baselines(tmp_path: Path) -> None:
    from benchmark import create_dev_pilot_benchmark

    bm, _ = create_dev_pilot_benchmark(tmp_path / "bm")
    cfg_rag = ExperimentConfig(
        experiment_id="e_p5_rag",
        mode=ExperimentalMode.B4_RAG_GUIDANCE,
        inference_origin=InferenceOrigin.MOCK,
        model_tag="granite4.2:3b-q4_K_M",
        benchmark_path=str(bm),
        output_dir=str(tmp_path / "runs"),
        enable_resource_monitoring=False,
    )
    with pytest.raises(ValueError):
        ExperimentRunner(cfg_rag, repo_root=tmp_path)

    cfg_frozen = ExperimentConfig(
        experiment_id="e_p5_frozen",
        mode=ExperimentalMode.B6_APIA_SLM,
        regime=ExecutionRegime.FROZEN_MEMORY,
        inference_origin=InferenceOrigin.MOCK,
        model_tag="granite4.2:3b-q4_K_M",
        benchmark_path=str(bm),
        output_dir=str(tmp_path / "runs"),
        enable_resource_monitoring=False,
    )
    with pytest.raises(ValueError):
        ExperimentRunner(cfg_frozen, repo_root=tmp_path)
