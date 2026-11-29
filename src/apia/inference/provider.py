"""Inference provider interfaces, Ollama REST adapter, and deterministic mock adapter."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from apia.contracts import (
    APPROVED_EMBEDDING_MODEL,
    APPROVED_LANGUAGE_MODELS,
    FailureCategory,
    InferenceConfig,
    InferenceOrigin,
    InferenceRequest,
    InferenceResponse,
)


@dataclass(frozen=True)
class ModelInventoryEntry:
    """Verified metadata for a local Ollama model."""

    name: str
    digest: str | None
    size_bytes: int | None
    parameter_size: str | None
    exact_parameter_count: int | None
    quantization_level: str | None
    family: str | None
    context_length: int | None
    embedding_length: int | None
    capabilities: list[str]
    is_approved: bool


@dataclass(frozen=True)
class LoadedModelStatus:
    """Snapshot of a resident model reported by Ollama /api/ps."""

    name: str
    digest: str | None
    size_bytes: int | None
    size_vram_bytes: int | None
    context_length: int | None
    expires_at: str | None


class InferenceProvider(ABC):
    """Abstract interface shared by real Ollama and deterministic mock providers."""

    @property
    @abstractmethod
    def origin(self) -> InferenceOrigin:
        """Whether this provider performs real inference or deterministic mocking."""

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        """Check whether the inference backend is reachable."""

    @abstractmethod
    def list_models(self) -> list[ModelInventoryEntry]:
        """Return available models and metadata."""

    @abstractmethod
    def get_residency(self) -> list[LoadedModelStatus]:
        """Return currently resident models."""

    @abstractmethod
    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Execute a structured generation request (plan, repair, or bind)."""

    @abstractmethod
    def embed(self, model_tag: str, text: str, keep_alive: str = "15m", timeout_s: float = 30.0) -> InferenceResponse:
        """Compute a text embedding vector."""


class OllamaProvider(InferenceProvider):
    """Lightweight REST client for local Ollama (supports injected httpx transport for testing)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        transport: httpx.BaseTransport | None = None,
        allow_unapproved_models: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self.allow_unapproved_models = allow_unapproved_models
        self._approved_set = set(APPROVED_LANGUAGE_MODELS) | {APPROVED_EMBEDDING_MODEL}

    @property
    def origin(self) -> InferenceOrigin:
        return InferenceOrigin.REAL_OLLAMA

    def _client(self, timeout_s: float) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=self._transport)

    def _validate_model_approved(self, model_tag: str) -> None:
        if not self.allow_unapproved_models and model_tag not in self._approved_set:
            raise ValueError(f"Unapproved model tag {model_tag!r}; silent substitution is prohibited")

    def health_check(self) -> tuple[bool, str]:
        try:
            with self._client(4.0) as client:
                resp = client.get("/api/tags")
                resp.raise_for_status()
                return True, "ok"
        except Exception as exc:
            return False, str(exc)

    def show_model(self, model_tag: str) -> dict[str, Any]:
        with self._client(8.0) as client:
            resp = client.post("/api/show", json={"model": model_tag})
            resp.raise_for_status()
            return dict(resp.json())

    def list_models(self, include_show: bool = True) -> list[ModelInventoryEntry]:
        with self._client(8.0) as client:
            resp = client.get("/api/tags")
            resp.raise_for_status()
            data = resp.json()

        entries: list[ModelInventoryEntry] = []
        for item in data.get("models", []):
            name = str(item.get("name", ""))
            details = item.get("details") or {}
            show_data: dict[str, Any] = {}
            if include_show:
                try:
                    show_data = self.show_model(name)
                except Exception:
                    show_data = {}
            mi = show_data.get("model_info") or {}
            arch = mi.get("general.architecture") or details.get("family")
            ctx_len = details.get("context_length")
            emb_len = details.get("embedding_length")
            if arch:
                ctx_len = ctx_len or mi.get(f"{arch}.context_length")
                emb_len = emb_len or mi.get(f"{arch}.embedding_length")
            param_count = mi.get("general.parameter_count")
            caps = list(show_data.get("capabilities") or item.get("capabilities") or [])
            entries.append(
                ModelInventoryEntry(
                    name=name,
                    digest=item.get("digest"),
                    size_bytes=item.get("size"),
                    parameter_size=details.get("parameter_size"),
                    exact_parameter_count=int(param_count) if param_count is not None else None,
                    quantization_level=details.get("quantization_level"),
                    family=details.get("family"),
                    context_length=int(ctx_len) if ctx_len is not None else None,
                    embedding_length=int(emb_len) if emb_len is not None else None,
                    capabilities=caps,
                    is_approved=name in self._approved_set,
                )
            )
        return entries

    def get_residency(self) -> list[LoadedModelStatus]:
        with self._client(5.0) as client:
            resp = client.get("/api/ps")
            resp.raise_for_status()
            data = resp.json()
        out: list[LoadedModelStatus] = []
        for m in data.get("models", []):
            out.append(
                LoadedModelStatus(
                    name=str(m.get("name", "")),
                    digest=m.get("digest"),
                    size_bytes=m.get("size"),
                    size_vram_bytes=m.get("size_vram"),
                    context_length=m.get("context_length"),
                    expires_at=m.get("expires_at"),
                )
            )
        return out

    def unload_model(self, model_tag: str, is_embedding: bool = False) -> bool:
        """Request immediate unload (keep_alive=0) and confirm via /api/ps."""
        try:
            with self._client(10.0) as client:
                if is_embedding:
                    client.post("/api/embed", json={"model": model_tag, "input": "", "keep_alive": 0})
                else:
                    client.post("/api/chat", json={"model": model_tag, "messages": [], "keep_alive": 0})
            resident = {m.name for m in self.get_residency()}
            return model_tag not in resident
        except Exception:
            return False

    @staticmethod
    def _ns_to_ms(val: Any) -> float | None:
        if val is None:
            return None
        return float(val) / 1_000_000.0

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        cfg: InferenceConfig = request.config
        self._validate_model_approved(cfg.model_tag)

        options: dict[str, Any] = {
            "temperature": cfg.temperature,
            "num_ctx": cfg.num_ctx,
            "num_predict": cfg.num_predict,
        }
        if cfg.seed is not None:
            options["seed"] = cfg.seed
        if cfg.num_gpu is not None:
            options["num_gpu"] = cfg.num_gpu
        if cfg.num_thread is not None:
            options["num_thread"] = cfg.num_thread

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_prompt})

        payload: dict[str, Any] = {
            "model": cfg.model_tag,
            "messages": messages,
            "stream": False,
            "keep_alive": cfg.keep_alive,
            "options": options,
        }
        if request.json_schema is not None:
            payload["format"] = request.json_schema
        else:
            payload["format"] = "json"
        if cfg.think is not None:
            payload["think"] = cfg.think

        t0 = time.perf_counter()
        unsupported: list[str] = []
        try:
            with self._client(cfg.timeout_seconds) as client:
                resp = client.post("/api/chat", json=payload)
                if resp.status_code == 400 and "think" in resp.text.lower() and "think" in payload:
                    # Record unsupported option explicitly instead of silently ignoring it
                    unsupported.append(f"think={cfg.think}")
                    return InferenceResponse(
                        origin=self.origin,
                        model_tag=cfg.model_tag,
                        success=False,
                        error_category=FailureCategory.UNSUPPORTED_OPTION,
                        error_message=f"Model/API rejected think option: {resp.text}",
                        unsupported_options=unsupported,
                        client_e2e_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                if resp.status_code == 400 and any(
                    kw in resp.text.lower() for kw in ("context", "num_ctx", "exceeds")
                ):
                    return InferenceResponse(
                        origin=self.origin,
                        model_tag=cfg.model_tag,
                        success=False,
                        error_category=FailureCategory.CONTEXT_OVERFLOW,
                        error_message=f"Context length exceeded or rejected: {resp.text}",
                        client_e2e_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                if resp.status_code == 404:
                    return InferenceResponse(
                        origin=self.origin,
                        model_tag=cfg.model_tag,
                        success=False,
                        error_category=FailureCategory.MODEL_UNAVAILABLE,
                        error_message=f"Model not found in Ollama: {cfg.model_tag}",
                        client_e2e_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                resp.raise_for_status()
                body = resp.json()
        except httpx.TimeoutException as exc:
            return InferenceResponse(
                origin=self.origin,
                model_tag=cfg.model_tag,
                success=False,
                error_category=FailureCategory.MODEL_TIMEOUT,
                error_message=str(exc),
                client_e2e_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            return InferenceResponse(
                origin=self.origin,
                model_tag=cfg.model_tag,
                success=False,
                error_category=FailureCategory.MODEL_UNAVAILABLE,
                error_message=str(exc),
                client_e2e_ms=(time.perf_counter() - t0) * 1000.0,
            )

        client_ms = (time.perf_counter() - t0) * 1000.0
        msg = body.get("message") or {}
        thinking_txt = msg.get("thinking")
        if cfg.think is False and thinking_txt:
            unsupported.append("think=false_ignored_by_model")
        in_tok = body.get("prompt_eval_count")
        if in_tok is not None and int(in_tok) >= cfg.num_ctx:
            return InferenceResponse(
                origin=self.origin,
                model_tag=cfg.model_tag,
                model_digest=body.get("model_digest"),
                success=False,
                raw_text=str(msg.get("content", "")),
                thinking_text=thinking_txt,
                error_category=FailureCategory.CONTEXT_OVERFLOW,
                error_message=f"prompt_eval_count ({in_tok}) >= num_ctx ({cfg.num_ctx})",
                unsupported_options=unsupported,
                input_tokens=in_tok,
                output_tokens=body.get("eval_count"),
                server_total_ms=self._ns_to_ms(body.get("total_duration")),
                server_load_ms=self._ns_to_ms(body.get("load_duration")),
                server_prompt_eval_ms=self._ns_to_ms(body.get("prompt_eval_duration")),
                server_eval_ms=self._ns_to_ms(body.get("eval_duration")),
                client_e2e_ms=client_ms,
                raw_metadata={k: v for k, v in body.items() if k not in {"message"}},
            )

        return InferenceResponse(
            origin=self.origin,
            model_tag=cfg.model_tag,
            model_digest=body.get("model_digest"),
            success=True,
            raw_text=str(msg.get("content", "")),
            thinking_text=thinking_txt,
            unsupported_options=unsupported,
            input_tokens=body.get("prompt_eval_count"),
            output_tokens=body.get("eval_count"),
            server_total_ms=self._ns_to_ms(body.get("total_duration")),
            server_load_ms=self._ns_to_ms(body.get("load_duration")),
            server_prompt_eval_ms=self._ns_to_ms(body.get("prompt_eval_duration")),
            server_eval_ms=self._ns_to_ms(body.get("eval_duration")),
            client_e2e_ms=client_ms,
            raw_metadata={
                k: v
                for k, v in body.items()
                if k not in {"message"}
            },
        )

    def embed(
        self, model_tag: str, text: str, keep_alive: str = "15m", timeout_s: float = 30.0
    ) -> InferenceResponse:
        self._validate_model_approved(model_tag)
        t0 = time.perf_counter()
        try:
            with self._client(timeout_s) as client:
                resp = client.post(
                    "/api/embed",
                    json={"model": model_tag, "input": text, "keep_alive": keep_alive},
                )
                if resp.status_code == 404:
                    return InferenceResponse(
                        origin=self.origin,
                        model_tag=model_tag,
                        success=False,
                        error_category=FailureCategory.MODEL_UNAVAILABLE,
                        error_message=f"Embedding model not found: {model_tag}",
                        client_e2e_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                resp.raise_for_status()
                body = resp.json()
        except httpx.TimeoutException as exc:
            return InferenceResponse(
                origin=self.origin,
                model_tag=model_tag,
                success=False,
                error_category=FailureCategory.MODEL_TIMEOUT,
                error_message=str(exc),
                client_e2e_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            return InferenceResponse(
                origin=self.origin,
                model_tag=model_tag,
                success=False,
                error_category=FailureCategory.MODEL_UNAVAILABLE,
                error_message=str(exc),
                client_e2e_ms=(time.perf_counter() - t0) * 1000.0,
            )

        client_ms = (time.perf_counter() - t0) * 1000.0
        embs = body.get("embeddings") or []
        vec = list(embs[0]) if embs else None
        return InferenceResponse(
            origin=self.origin,
            model_tag=model_tag,
            success=vec is not None,
            embedding=vec,
            input_tokens=body.get("prompt_eval_count"),
            server_total_ms=self._ns_to_ms(body.get("total_duration")),
            server_load_ms=self._ns_to_ms(body.get("load_duration")),
            client_e2e_ms=client_ms,
            raw_metadata={k: v for k, v in body.items() if k != "embeddings"},
        )


class MockInferenceProvider(InferenceProvider):
    """Deterministic mock inference provider for offline testing and Phase 2 infrastructure verification."""

    def __init__(
        self,
        handler: Callable[[InferenceRequest], InferenceResponse] | None = None,
        responses: list[InferenceResponse] | None = None,
        embedder: Callable[[str, str], list[float]] | None = None,
        available_models: list[ModelInventoryEntry] | None = None,
    ) -> None:
        self._handler = handler
        self._queue = list(responses or [])
        self._embedder = embedder
        self._available_models = available_models or []
        self.calls: list[InferenceRequest] = []

    @property
    def origin(self) -> InferenceOrigin:
        return InferenceOrigin.MOCK

    def health_check(self) -> tuple[bool, str]:
        return True, "mock_ok"

    def list_models(self) -> list[ModelInventoryEntry]:
        return list(self._available_models)

    def get_residency(self) -> list[LoadedModelStatus]:
        return []

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        self.calls.append(request)
        if self._queue:
            resp = self._queue.pop(0)
            return resp.model_copy(update={"origin": InferenceOrigin.MOCK})
        if self._handler is not None:
            resp = self._handler(request)
            return resp.model_copy(update={"origin": InferenceOrigin.MOCK})
        return InferenceResponse(
            origin=InferenceOrigin.MOCK,
            model_tag=request.config.model_tag,
            model_digest="mock-digest",
            success=True,
            raw_text=json.dumps({"action": "reject", "steps": [], "reason": "Default mock response"}),
            input_tokens=32,
            output_tokens=16,
            server_total_ms=1.0,
            client_e2e_ms=1.0,
        )

    def embed(
        self, model_tag: str, text: str, keep_alive: str = "15m", timeout_s: float = 30.0
    ) -> InferenceResponse:
        if self._embedder is not None:
            vec = self._embedder(model_tag, text)
        else:
            # Deterministic unit-norm hash vector for tests (never treated as real embeddings)
            acc = [0.0] * 16
            for i, ch in enumerate(text.encode("utf-8")):
                acc[i % 16] += float(ch)
            norm = sum(x * x for x in acc) ** 0.5 or 1.0
            vec = [x / norm for x in acc]
        return InferenceResponse(
            origin=InferenceOrigin.MOCK,
            model_tag=model_tag,
            model_digest="mock-embed-digest",
            success=True,
            embedding=vec,
            input_tokens=max(1, len(text.split())),
            server_total_ms=0.5,
            client_e2e_ms=0.5,
        )
