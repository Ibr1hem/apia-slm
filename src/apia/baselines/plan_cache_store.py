"""Persistent SQLite plan cache & RAG example store shared by B2, B3, and B4."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from apia.contracts import EMBEDDING_INDEX_VERSION, ArtifactKind, ExecutionPlan, InputArtifact
from apia.memory import ProceduralMemoryStore


def canonicalize_instruction_for_exact_cache(instruction: str, artifact_filename: str | None = None) -> str:
    """Normalize whitespace/case and replace ONLY the declared artifact filename with <artifact_file>."""
    norm = ProceduralMemoryStore.normalize_instruction(instruction)
    if not artifact_filename:
        return norm
    fname = Path(artifact_filename).name.strip().lower()
    if not fname:
        return norm
    pat = re.compile(rf"(?<![a-z0-9_]){re.escape(fname)}(?![a-z0-9_])")
    return pat.sub("<artifact_file>", norm)


class PlanCacheStore:
    """SQLite WAL store holding concrete acquisition plans and digest-verified embeddings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS plan_entries (
                    entry_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    instruction TEXT NOT NULL,
                    norm_instruction TEXT NOT NULL,
                    canonical_cache_key TEXT,
                    artifact_kind TEXT NOT NULL,
                    artifact_json TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    source_model_tag TEXT NOT NULL,
                    source_model_digest TEXT,
                    created_utc TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_plan_norm_kind
                    ON plan_entries(norm_instruction, artifact_kind);

                CREATE TABLE IF NOT EXISTS plan_embeddings (
                    entry_id TEXT PRIMARY KEY,
                    embedding_model_tag TEXT NOT NULL,
                    embedding_model_digest TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    index_version TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    FOREIGN KEY (entry_id) REFERENCES plan_entries(entry_id)
                );
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(plan_entries)").fetchall()}
            if "canonical_cache_key" not in cols:
                conn.execute("ALTER TABLE plan_entries ADD COLUMN canonical_cache_key TEXT;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_plan_canon_kind ON plan_entries(canonical_cache_key, artifact_kind);"
            )
            missing = conn.execute(
                "SELECT entry_id, instruction, artifact_json FROM plan_entries WHERE canonical_cache_key IS NULL"
            ).fetchall()
            for eid, instr, art_json in missing:
                art = InputArtifact.model_validate_json(art_json)
                ckey = canonicalize_instruction_for_exact_cache(instr, art.filename)
                conn.execute("UPDATE plan_entries SET canonical_cache_key = ? WHERE entry_id = ?", (ckey, eid))

    def save_entry(
        self,
        entry_id: str,
        task_id: str,
        instruction: str,
        artifact_kind: ArtifactKind,
        artifact_summary: InputArtifact,
        plan: ExecutionPlan,
        source_model_tag: str,
        source_model_digest: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        norm = ProceduralMemoryStore.normalize_instruction(instruction)
        ckey = canonicalize_instruction_for_exact_cache(instruction, artifact_summary.filename)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO plan_entries
                (entry_id, task_id, instruction, norm_instruction, canonical_cache_key, artifact_kind, artifact_json,
                 plan_json, source_model_tag, source_model_digest, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    task_id,
                    instruction,
                    norm,
                    ckey,
                    artifact_kind.value,
                    artifact_summary.model_dump_json(),
                    plan.model_dump_json(),
                    source_model_tag,
                    source_model_digest,
                    now,
                ),
            )

    def save_embedding(
        self,
        entry_id: str,
        model_tag: str,
        model_digest: str,
        vector: list[float],
        index_version: str = EMBEDDING_INDEX_VERSION,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO plan_embeddings
                (entry_id, embedding_model_tag, embedding_model_digest, embedding_dim,
                 index_version, vector_json, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (entry_id, model_tag, model_digest, len(vector), index_version, json.dumps(vector), now),
            )

    def lookup_exact(
        self,
        instruction: str,
        artifact_kind: ArtifactKind,
        artifact_filename: str | None = None,
    ) -> list[dict[str, Any]]:
        ckey = canonicalize_instruction_for_exact_cache(instruction, artifact_filename)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT entry_id, task_id, instruction, artifact_kind, artifact_json, plan_json, source_model_tag
                FROM plan_entries
                WHERE canonical_cache_key = ? AND artifact_kind = ?
                ORDER BY entry_id ASC
                """,
                (ckey, artifact_kind.value),
            ).fetchall()
        return [
            {
                "entry_id": r[0],
                "task_id": r[1],
                "instruction": r[2],
                "artifact_kind": r[3],
                "artifact": InputArtifact.model_validate_json(r[4]),
                "plan": ExecutionPlan.model_validate_json(r[5]),
                "source_model_tag": r[6],
            }
            for r in rows
        ]

    def list_all_entries(self, artifact_kind: ArtifactKind | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if artifact_kind is None:
                rows = conn.execute(
                    "SELECT entry_id, task_id, instruction, artifact_kind, artifact_json, plan_json, source_model_tag FROM plan_entries ORDER BY entry_id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT entry_id, task_id, instruction, artifact_kind, artifact_json, plan_json, source_model_tag FROM plan_entries WHERE artifact_kind=? ORDER BY entry_id ASC",
                    (artifact_kind.value,),
                ).fetchall()
        return [
            {
                "entry_id": r[0],
                "task_id": r[1],
                "instruction": r[2],
                "artifact_kind": r[3],
                "artifact": InputArtifact.model_validate_json(r[4]),
                "plan": ExecutionPlan.model_validate_json(r[5]),
                "source_model_tag": r[6],
            }
            for r in rows
        ]

    def get_compatible_embeddings(
        self,
        model_tag: str,
        model_digest: str,
        expected_dim: int,
        index_version: str = EMBEDDING_INDEX_VERSION,
    ) -> tuple[dict[str, list[float]], list[str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT entry_id, embedding_model_tag, embedding_model_digest, embedding_dim, index_version, vector_json FROM plan_embeddings"
            ).fetchall()
        valid: dict[str, list[float]] = {}
        warnings: list[str] = []
        for eid, tag, digest, dim, iv, vjson in rows:
            if tag != model_tag:
                warnings.append(f"{eid}: tag_mismatch")
                continue
            if digest != model_digest:
                warnings.append(f"{eid}: stale_digest({digest}!={model_digest})")
                continue
            if dim != expected_dim:
                warnings.append(f"{eid}: dim_mismatch({dim}!={expected_dim})")
                continue
            if iv != index_version:
                warnings.append(f"{eid}: index_mismatch")
                continue
            vec = json.loads(vjson)
            if len(vec) != expected_dim:
                warnings.append(f"{eid}: vector_len_mismatch")
                continue
            valid[eid] = vec
        return valid, warnings

    def storage_metrics(self) -> dict[str, int]:
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        with self._connect() as conn:
            entries = conn.execute("SELECT COUNT(*) FROM plan_entries").fetchone()[0]
            embs = conn.execute("SELECT COUNT(*) FROM plan_embeddings").fetchone()[0]
        return {
            "db_bytes": int(db_bytes),
            "entry_count": int(entries),
            "embedding_count": int(embs),
        }
