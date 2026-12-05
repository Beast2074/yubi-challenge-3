"""Canonical serialization and cryptographic hashing for determinism and replay.

Invariants:
    - Identical logical values produce byte-identical canonical JSON and SHA-256 digests.
    - Rolling journal hashes bind every new event to the entire preceding history.
"""

from __future__ import annotations

import dataclasses
import hashlib
from enum import Enum
from pathlib import Path
from typing import Any

import orjson
from pydantic import BaseModel

GENESIS_HASH = "0" * 64


def _normalize(value: Any) -> Any:
    """Convert Pydantic models, dataclasses, Paths, and Enums into JSON primitives."""
    if isinstance(value, BaseModel):
        return _normalize(value.model_dump(mode="json"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _normalize(dataclasses.asdict(value))
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize `payload` into deterministic sorted UTF-8 JSON bytes."""
    normalized = _normalize(payload)
    return orjson.dumps(
        normalized,
        option=orjson.OPT_SORT_KEYS | orjson.OPT_SERIALIZE_NUMPY,
    )


def sha256_hex(data: bytes | str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of bytes or UTF-8 string."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def hash_object(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest of any supported Python/Pydantic object."""
    return sha256_hex(canonical_json_bytes(payload))


def chain_hash(prev_hash: str, record: Any) -> str:
    """Advance a rolling hash chain by binding `record` to `prev_hash`."""
    payload = prev_hash.encode("ascii") + b":" + canonical_json_bytes(record)
    return sha256_hex(payload)
