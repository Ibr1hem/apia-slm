"""Minimal input artifact metadata inspector (shared across baselines)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Literal

from apia.contracts import ArtifactKind, ColumnSchema, InputArtifact


def _infer_col_type(values: list[str]) -> tuple[Literal["numeric", "string", "boolean", "empty"], int]:
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    null_cnt = len(values) - len(non_empty)
    if not non_empty:
        return "empty", null_cnt
    lowered = {v.lower() for v in non_empty}
    if lowered.issubset({"true", "false"}):
        return "boolean", null_cnt
    is_num = True
    for v in non_empty:
        try:
            float(v)
        except ValueError:
            is_num = False
            break
    return ("numeric" if is_num else "string"), null_cnt


def inspect_artifact(workspace_dir: Path, filename: str, artifact_id: str | None = None) -> InputArtifact:
    """Inspect structural file metadata safely inside workspace_dir without solving any task."""
    path = (workspace_dir / filename).resolve()
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    suffix = path.suffix.lower()
    kind_map = {
        ".csv": ArtifactKind.CSV,
        ".json": ArtifactKind.JSON,
        ".txt": ArtifactKind.TXT,
        ".md": ArtifactKind.MD,
        ".log": ArtifactKind.TXT,
    }
    kind = kind_map.get(suffix, ArtifactKind.UNKNOWN)
    art_id = artifact_id or sha[:12]

    if kind == ArtifactKind.CSV:
        try:
            text = raw.decode("utf-8-sig")
            reader = csv.DictReader(text.splitlines())
            if not reader.fieldnames:
                return InputArtifact(
                    artifact_id=art_id,
                    filename=filename,
                    kind=kind,
                    size_bytes=len(raw),
                    sha256=sha,
                    metadata_error="Empty CSV header",
                )
            rows = list(reader)
            cols = []
            for col in reader.fieldnames:
                ctype, ncnt = _infer_col_type([str(r.get(col, "")) for r in rows])
                cols.append(ColumnSchema(name=col, inferred_type=ctype, null_count=ncnt))
            return InputArtifact(
                artifact_id=art_id,
                filename=filename,
                kind=kind,
                size_bytes=len(raw),
                sha256=sha,
                row_count=len(rows),
                columns=cols,
            )
        except Exception as exc:
            return InputArtifact(
                artifact_id=art_id,
                filename=filename,
                kind=kind,
                size_bytes=len(raw),
                sha256=sha,
                metadata_error=str(exc),
            )

    if kind == ArtifactKind.JSON:
        try:
            obj = json.loads(raw.decode("utf-8-sig"))
            top_keys = sorted(obj.keys()) if isinstance(obj, dict) else []
            rc = len(obj) if isinstance(obj, list) else None
            return InputArtifact(
                artifact_id=art_id,
                filename=filename,
                kind=kind,
                size_bytes=len(raw),
                sha256=sha,
                row_count=rc,
                json_top_keys=top_keys,
            )
        except Exception as exc:
            return InputArtifact(
                artifact_id=art_id,
                filename=filename,
                kind=kind,
                size_bytes=len(raw),
                sha256=sha,
                metadata_error=str(exc),
            )

    if kind in {ArtifactKind.TXT, ArtifactKind.MD}:
        try:
            text = raw.decode("utf-8-sig")
            return InputArtifact(
                artifact_id=art_id,
                filename=filename,
                kind=kind,
                size_bytes=len(raw),
                sha256=sha,
                line_count=len(text.splitlines()),
            )
        except Exception as exc:
            return InputArtifact(
                artifact_id=art_id,
                filename=filename,
                kind=kind,
                size_bytes=len(raw),
                sha256=sha,
                metadata_error=str(exc),
            )

    return InputArtifact(
        artifact_id=art_id,
        filename=filename,
        kind=kind,
        size_bytes=len(raw),
        sha256=sha,
        metadata_error=f"Unsupported extension: {suffix}",
    )
