"""Canonical experiment identities and atomic JSON records."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def configuration_hash(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(path: Path, content: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".record-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def validate_completed(record: dict, expected: dict) -> None:
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Completed run identity mismatch: {key}")
    if record.get("status") != "complete":
        raise ValueError("Run is incomplete")
    epochs = int(expected["epochs"])
    if [item.get("epoch") for item in record.get("epoch_records", [])] != list(range(1, epochs + 1)):
        raise ValueError("Completed run has missing, duplicate or unordered epochs")


def source_fingerprint(root: Path) -> str:
    root = Path(root)
    paths = sorted((root / "src").rglob("*.py"))
    paths += [root / name for name in ("pyproject.toml", "uv.lock") if (root / name).exists()]
    contents = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return configuration_hash(contents)
