#!/usr/bin/env python3
"""Warn when a CSV under data/ grows large (demo hook; fail-open on parse errors)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

THRESHOLD_MB = 2.0


def _extract_path(payload: dict) -> Path | None:
    """Best-effort path extraction for Cursor hook stdin (schema may vary)."""
    candidates: list[str] = []
    for key in ("filePath", "path", "file", "uri"):
        val = payload.get(key)
        if isinstance(val, str):
            candidates.append(val)
        elif isinstance(val, dict):
            inner = val.get("path") or val.get("fsPath")
            if isinstance(inner, str):
                candidates.append(inner)
    for raw in candidates:
        p = Path(raw.replace("file://", ""))
        if raw and p.suffix:
            return p
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0

    path = _extract_path(payload)
    if path is None or not path.exists() or not path.is_file():
        return 0

    parts = {str(x).lower() for x in path.parts}
    if "data" not in parts:
        return 0
    if path.suffix.lower() != ".csv":
        return 0

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb >= THRESHOLD_MB:
        print(
            f"[cursor-hook] Large CSV under data/: {path} ({size_mb:.1f} MB). "
            f"Consider git-lfs, compression, or excluding from commits.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
