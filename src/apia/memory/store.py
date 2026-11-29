"""SQLite-backed persistent procedural memory with immutable snapshots and dimension-safe embeddings."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from apia.contracts import EMBEDDING_INDEX_VERSION, SkillIR, SkillStatus


class FrozenMemoryViolationError(RuntimeError):
    """Raised when an operation attempts to mutate a frozen procedural memory snapshot."""


def compute_skill_content_hash(skill: SkillIR) -> str:
    """Compute canonical SHA-256 over immutable procedural structure (excluding lifecycle/stats)."""
    core = {
        "skill_id": skill.skill_id,
        "version": skill.version,
        "representation_version": skill.representation_version,
        "executor_version": skill.executor_version,
        "signature": skill.signature.model_dump(mode="json"),
        "parameters": {k: v.model_dump(mode="json") for k, v in sorted(skill.parameters.items())},
        "steps": [s.model_dump(mode="json") for s in skill.steps],
        "preconditions": skill.preconditions,
        "postconditions": skill.postconditions,
        "input_artifact_kind": skill.input_artifact_kind.value,
        "output_type": skill.output_type.value,
    }
    raw = json.dumps(core, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ProceduralMemoryStore:
    """Lightweight SQLite WAL procedural memory with separated immutable content and mutable stats."""

    def __init__(self, db_path: Path, frozen: bool = False) -> None:
        self.db_path = db_path.resolve()
        self.frozen = frozen
        self._snapshot_hash: str | None = None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.frozen or not self.db_path.exists():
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

    def _ensure_mutable(self, action: str) -> None:
        if self.frozen:
            raise FrozenMemoryViolationError(f"Blocked attempt to {action} on frozen procedural memory")

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS skills (
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    signature_id TEXT NOT NULL,
                    operation_family TEXT NOT NULL,
                    canonical_norm TEXT NOT NULL,
                    input_artifact_kind TEXT NOT NULL,
                    output_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    source_model_tag TEXT NOT NULL,
                    source_model_digest TEXT,
                    skill_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    PRIMARY KEY (skill_id, version)
                );
                CREATE INDEX IF NOT EXISTS idx_skills_status ON skills(status);
                CREATE INDEX IF NOT EXISTS idx_skills_sig ON skills(signature_id);
                CREATE INDEX IF NOT EXISTS idx_skills_canon ON skills(canonical_norm);

                CREATE TABLE IF NOT EXISTS skill_stats (
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    usage_count INTEGER NOT NULL DEFAULT 0,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    quarantine_strikes INTEGER NOT NULL DEFAULT 0,
                    last_used_utc TEXT,
                    PRIMARY KEY (skill_id, version),
                    FOREIGN KEY (skill_id, version) REFERENCES skills(skill_id, version)
                );

                CREATE TABLE IF NOT EXISTS skill_embeddings (
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    embedding_model_tag TEXT NOT NULL,
                    embedding_model_digest TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    index_version TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    PRIMARY KEY (skill_id, version, embedding_model_tag, index_version),
                    FOREIGN KEY (skill_id, version) REFERENCES skills(skill_id, version)
                );

                CREATE TABLE IF NOT EXISTS acquisition_attempts (
                    attempt_key TEXT PRIMARY KEY,
                    source_run_id TEXT,
                    task_id TEXT NOT NULL,
                    model_tag TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    skill_id TEXT,
                    skill_version INTEGER,
                    probes_passed INTEGER NOT NULL DEFAULT 0,
                    probes_failed INTEGER NOT NULL DEFAULT 0,
                    metamorphic_passed INTEGER NOT NULL DEFAULT 0,
                    metamorphic_failed INTEGER NOT NULL DEFAULT 0,
                    cost_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS skill_lifecycle_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    from_status TEXT,
                    to_status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def normalize_instruction(text: str) -> str:
        return " ".join(text.strip().lower().split())

    def find_duplicate_by_content_hash(self, content_hash: str) -> SkillIR | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT skill_json FROM skills WHERE content_sha256=? ORDER BY version DESC LIMIT 1",
                (content_hash,),
            ).fetchone()
        return SkillIR.model_validate_json(row[0]) if row else None

    def save_skill(self, skill: SkillIR) -> tuple[SkillIR, bool]:
        """Persist a SkillIR (returns (stored_skill, is_duplicate))."""
        self._ensure_mutable("save_skill")
        c_hash = compute_skill_content_hash(skill)
        existing = self.find_duplicate_by_content_hash(c_hash)
        if existing is not None:
            return existing, True

        now = datetime.now(UTC).isoformat()
        canon_norm = self.normalize_instruction(skill.canonical_instruction)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM skills WHERE skill_id=?",
                (skill.skill_id,),
            ).fetchone()
            max_ver = int(row[0]) if row else 0
            if skill.version <= max_ver:
                skill = skill.model_copy(update={"version": max_ver + 1})
                c_hash = compute_skill_content_hash(skill)
            conn.execute(
                """
                INSERT INTO skills (
                    skill_id, version, content_sha256, signature_id, operation_family,
                    canonical_norm, input_artifact_kind, output_type, status,
                    source_model_tag, source_model_digest, skill_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    skill.skill_id,
                    skill.version,
                    c_hash,
                    skill.signature.signature_id,
                    skill.signature.operation_family,
                    canon_norm,
                    skill.input_artifact_kind.value,
                    skill.output_type.value,
                    skill.status.value,
                    skill.source_model_tag,
                    skill.source_model_digest,
                    skill.model_dump_json(),
                    now,
                ),
            )
            conn.execute(
                "INSERT INTO skill_stats (skill_id, version) VALUES (?, ?)",
                (skill.skill_id, skill.version),
            )
            conn.execute(
                """
                INSERT INTO skill_lifecycle_events (skill_id, version, from_status, to_status, reason, created_utc)
                VALUES (?, ?, NULL, ?, 'initial_save', ?)
                """,
                (skill.skill_id, skill.version, skill.status.value, now),
            )
        return skill, False

    def get_skill(self, skill_id: str, version: int | None = None) -> SkillIR | None:
        with self._connect() as conn:
            if version is None:
                row = conn.execute(
                    "SELECT skill_json FROM skills WHERE skill_id=? ORDER BY version DESC LIMIT 1",
                    (skill_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT skill_json FROM skills WHERE skill_id=? AND version=?",
                    (skill_id, version),
                ).fetchone()
        return SkillIR.model_validate_json(row[0]) if row else None

    def list_skills(self, statuses: list[SkillStatus] | None = None) -> list[SkillIR]:
        with self._connect() as conn:
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                rows = conn.execute(
                    f"SELECT skill_json FROM skills WHERE status IN ({placeholders}) ORDER BY skill_id ASC, version DESC",
                    tuple(s.value for s in statuses),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT skill_json FROM skills ORDER BY skill_id ASC, version DESC"
                ).fetchall()
        return [SkillIR.model_validate_json(r[0]) for r in rows]

    def list_active_skills(self) -> list[SkillIR]:
        return self.list_skills([SkillStatus.VERIFIED])

    def update_status(self, skill_id: str, version: int, new_status: SkillStatus, reason: str) -> None:
        self._ensure_mutable(f"update_status({new_status.value})")
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status, skill_json FROM skills WHERE skill_id=? AND version=?",
                (skill_id, version),
            ).fetchone()
            if not row:
                raise KeyError(f"Skill {skill_id} v{version} not found")
            old_status = row[0]
            skill = SkillIR.model_validate_json(row[1]).model_copy(update={"status": new_status})
            conn.execute(
                "UPDATE skills SET status=?, skill_json=? WHERE skill_id=? AND version=?",
                (new_status.value, skill.model_dump_json(), skill_id, version),
            )
            conn.execute(
                """
                INSERT INTO skill_lifecycle_events (skill_id, version, from_status, to_status, reason, created_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (skill_id, version, old_status, new_status.value, reason, now),
            )

    def record_usage(self, skill_id: str, version: int, success: bool, strike_quarantine_limit: int = 1) -> SkillStatus:
        """Update mutable usage stats and optionally quarantine in Online mode (blocked in Frozen mode)."""
        self._ensure_mutable("record_usage")
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT usage_count, success_count, failure_count, quarantine_strikes FROM skill_stats WHERE skill_id=? AND version=?",
                (skill_id, version),
            ).fetchone()
            if not row:
                raise KeyError(f"Stats missing for {skill_id} v{version}")
            u, s, f_cnt, q_strikes = row
            u += 1
            if success:
                s += 1
            else:
                f_cnt += 1
                q_strikes += 1
            conn.execute(
                """
                UPDATE skill_stats
                SET usage_count=?, success_count=?, failure_count=?, quarantine_strikes=?, last_used_utc=?
                WHERE skill_id=? AND version=?
                """,
                (u, s, f_cnt, q_strikes, now, skill_id, version),
            )
        skill = self.get_skill(skill_id, version)
        assert skill is not None
        if not success and q_strikes >= strike_quarantine_limit and skill.status == SkillStatus.VERIFIED:
            self.update_status(skill_id, version, SkillStatus.QUARANTINED, f"Runtime failure strikes={q_strikes}")
            return SkillStatus.QUARANTINED
        return skill.status

    def get_stats(self, skill_id: str, version: int) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT usage_count, success_count, failure_count, quarantine_strikes, last_used_utc "
                "FROM skill_stats WHERE skill_id=? AND version=?",
                (skill_id, version),
            ).fetchone()
        if not row:
            return {}
        return {
            "usage_count": row[0],
            "success_count": row[1],
            "failure_count": row[2],
            "quarantine_strikes": row[3],
            "last_used_utc": row[4],
        }

    def save_embedding(
        self,
        skill_id: str,
        version: int,
        model_tag: str,
        model_digest: str,
        vector: list[float],
        index_version: str = EMBEDDING_INDEX_VERSION,
    ) -> None:
        self._ensure_mutable("save_embedding")
        if not vector:
            raise ValueError("Cannot store empty embedding vector")
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO skill_embeddings (
                    skill_id, version, embedding_model_tag, embedding_model_digest,
                    embedding_dim, index_version, vector_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    skill_id,
                    version,
                    model_tag,
                    model_digest,
                    len(vector),
                    index_version,
                    json.dumps(vector),
                    now,
                ),
            )

    def get_compatible_embeddings(
        self,
        model_tag: str,
        model_digest: str,
        expected_dim: int,
        index_version: str = EMBEDDING_INDEX_VERSION,
    ) -> tuple[dict[tuple[str, int], list[float]], list[str]]:
        """Load cached embeddings strictly matching tag, digest, dimension, and index_version."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.skill_id, e.version, e.embedding_model_digest, e.embedding_dim, e.index_version, e.vector_json
                FROM skill_embeddings e
                JOIN skills s ON e.skill_id = s.skill_id AND e.version = s.version
                WHERE s.status = 'verified' AND e.embedding_model_tag = ?
                """,
                (model_tag,),
            ).fetchall()

        valid: dict[tuple[str, int], list[float]] = {}
        rejected_reasons: list[str] = []
        for sid, ver, dig, dim, idx_ver, vec_json in rows:
            if dig != model_digest:
                rejected_reasons.append(f"{sid}v{ver}: stale_digest({dig}!={model_digest})")
                continue
            if dim != expected_dim:
                rejected_reasons.append(f"{sid}v{ver}: dim_mismatch({dim}!={expected_dim})")
                continue
            if idx_ver != index_version:
                rejected_reasons.append(f"{sid}v{ver}: stale_index({idx_ver}!={index_version})")
                continue
            vec = json.loads(vec_json)
            if len(vec) != expected_dim:
                rejected_reasons.append(f"{sid}v{ver}: vector_len_mismatch({len(vec)}!={expected_dim})")
                continue
            valid[(sid, int(ver))] = vec
        return valid, rejected_reasons

    def record_acquisition_attempt(
        self,
        attempt_key: str,
        source_run_id: str | None,
        task_id: str,
        model_tag: str,
        outcome: str,
        reason: str,
        skill_id: str | None = None,
        skill_version: int | None = None,
        probes_passed: int = 0,
        probes_failed: int = 0,
        metamorphic_passed: int = 0,
        metamorphic_failed: int = 0,
        cost: dict[str, Any] | None = None,
    ) -> None:
        self._ensure_mutable("record_acquisition_attempt")
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO acquisition_attempts (
                    attempt_key, source_run_id, task_id, model_tag, outcome, reason,
                    skill_id, skill_version, probes_passed, probes_failed,
                    metamorphic_passed, metamorphic_failed, cost_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_key,
                    source_run_id,
                    task_id,
                    model_tag,
                    outcome,
                    reason,
                    skill_id,
                    skill_version,
                    probes_passed,
                    probes_failed,
                    metamorphic_passed,
                    metamorphic_failed,
                    json.dumps(cost or {}),
                    now,
                ),
            )

    def list_acquisition_attempts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT attempt_key, task_id, model_tag, outcome, reason, skill_id, skill_version, "
                "probes_passed, probes_failed, metamorphic_passed, metamorphic_failed, cost_json, created_utc "
                "FROM acquisition_attempts ORDER BY created_utc ASC"
            ).fetchall()
        return [
            {
                "attempt_key": r[0],
                "task_id": r[1],
                "model_tag": r[2],
                "outcome": r[3],
                "reason": r[4],
                "skill_id": r[5],
                "skill_version": r[6],
                "probes_passed": r[7],
                "probes_failed": r[8],
                "metamorphic_passed": r[9],
                "metamorphic_failed": r[10],
                "cost": json.loads(r[11]),
                "created_utc": r[12],
            }
            for r in rows
        ]

    def export_frozen_snapshot(self, out_path: Path) -> dict[str, Any]:
        """Export verified skills and embeddings as a content-addressed immutable snapshot."""
        verified = self.list_active_skills()
        with self._connect() as conn:
            emb_rows = conn.execute(
                """
                SELECT e.skill_id, e.version, e.embedding_model_tag, e.embedding_model_digest,
                       e.embedding_dim, e.index_version, e.vector_json
                FROM skill_embeddings e
                JOIN skills s ON e.skill_id = s.skill_id AND e.version = s.version
                WHERE s.status = 'verified'
                ORDER BY e.skill_id ASC, e.version ASC
                """
            ).fetchall()

        payload = {
            "snapshot_version": "1.0.0",
            "created_utc": datetime.now(UTC).isoformat(),
            "skills": [s.model_dump(mode="json") for s in verified],
            "embeddings": [
                {
                    "skill_id": r[0],
                    "version": r[1],
                    "embedding_model_tag": r[2],
                    "embedding_model_digest": r[3],
                    "embedding_dim": r[4],
                    "index_version": r[5],
                    "vector": json.loads(r[6]),
                }
                for r in emb_rows
            ],
        }
        canonical = json.dumps({"skills": payload["skills"], "embeddings": payload["embeddings"]}, sort_keys=True)
        payload["snapshot_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    @classmethod
    def from_frozen_snapshot(cls, snapshot_path: Path, db_path: Path) -> ProceduralMemoryStore:
        """Verify snapshot SHA-256, materialize a fresh SQLite DB, and lock it in frozen mode."""
        data = json.loads(snapshot_path.read_text(encoding="utf-8"))
        canonical = json.dumps({"skills": data["skills"], "embeddings": data["embeddings"]}, sort_keys=True)
        expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if data.get("snapshot_sha256") != expected:
            raise ValueError("Frozen snapshot integrity check failed: SHA-256 mismatch")

        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{db_path}{suffix}")
            if p.exists():
                p.unlink()
        temp_store = cls(db_path, frozen=False)
        for s_raw in data["skills"]:
            temp_store.save_skill(SkillIR.model_validate(s_raw))
        for e_raw in data["embeddings"]:
            temp_store.save_embedding(
                skill_id=e_raw["skill_id"],
                version=int(e_raw["version"]),
                model_tag=e_raw["embedding_model_tag"],
                model_digest=e_raw["embedding_model_digest"],
                vector=e_raw["vector"],
                index_version=e_raw["index_version"],
            )
        frozen_store = cls(db_path, frozen=True)
        frozen_store._snapshot_hash = expected
        return frozen_store

    def verify_frozen_integrity(self, snapshot_path: Path) -> bool:
        """Confirm that the frozen DB still matches the snapshot SHA-256."""
        data = json.loads(snapshot_path.read_text(encoding="utf-8"))
        canonical_snap = json.dumps({"skills": data["skills"], "embeddings": data["embeddings"]}, sort_keys=True)
        snap_hash = hashlib.sha256(canonical_snap.encode("utf-8")).hexdigest()
        current_skills = [s.model_dump(mode="json") for s in self.list_active_skills()]
        with self._connect() as conn:
            emb_rows = conn.execute(
                """
                SELECT e.skill_id, e.version, e.embedding_model_tag, e.embedding_model_digest,
                       e.embedding_dim, e.index_version, e.vector_json
                FROM skill_embeddings e
                JOIN skills s ON e.skill_id = s.skill_id AND e.version = s.version
                WHERE s.status = 'verified'
                ORDER BY e.skill_id ASC, e.version ASC
                """
            ).fetchall()
        current_embs = [
            {
                "skill_id": r[0],
                "version": r[1],
                "embedding_model_tag": r[2],
                "embedding_model_digest": r[3],
                "embedding_dim": r[4],
                "index_version": r[5],
                "vector": json.loads(r[6]),
            }
            for r in emb_rows
        ]
        cur_hash = hashlib.sha256(json.dumps({"skills": current_skills, "embeddings": current_embs}, sort_keys=True).encode("utf-8")).hexdigest()
        return cur_hash == snap_hash and data.get("snapshot_sha256") == snap_hash

    def storage_metrics(self) -> dict[str, int]:
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        with self._connect() as conn:
            emb_cnt, idx_bytes = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(vector_json)), 0) FROM skill_embeddings"
            ).fetchone()
            tot_skills = conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0]
            ver_skills = conn.execute("SELECT COUNT(*) FROM skills WHERE status='verified'").fetchone()[0]
        return {
            "db_bytes": int(db_bytes),
            "embedding_count": int(emb_cnt),
            "embedding_index_bytes": int(idx_bytes),
            "total_skills": int(tot_skills),
            "verified_skills": int(ver_skills),
        }
