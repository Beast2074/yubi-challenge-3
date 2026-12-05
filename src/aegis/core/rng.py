"""Hierarchical deterministic random number streams using NumPy PCG64.

Invariants:
    - All randomness derives from a single integer `master_seed` via `SeedSequence`.
    - Child streams are keyed by `(label, index)` using deterministic SHA-256 `spawn_key`
      words so stream outputs do not depend on component initialization order.
    - Duplicate `(label, index)` spawning raises `ValueError` unless `allow_repeat=True`.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np


def _label_spawn_key(label: str, index: int) -> tuple[int, int, int, int]:
    """Map `(label, index)` deterministically to four unsigned 32-bit integers."""
    digest = hashlib.sha256(f"{label}:{index}".encode()).digest()
    w0, w1, w2, w3 = struct.unpack("<4I", digest[:16])
    return (int(w0), int(w1), int(w2), int(w3))


class RngStreams:
    """Deterministic `SeedSequence`-backed factory for `Generator(PCG64)` streams."""

    def __init__(self, master_seed: int) -> None:
        if master_seed < 0:
            raise ValueError(f"master_seed must be >= 0, got {master_seed}")
        self._master_seed = int(master_seed)
        self._root = np.random.SeedSequence(self._master_seed)
        self._issued: set[tuple[str, int]] = set()

    @property
    def master_seed(self) -> int:
        """Return the master integer seed."""
        return self._master_seed

    def spawn(
        self,
        label: str,
        index: int = 0,
        *,
        allow_repeat: bool = False,
    ) -> np.random.Generator:
        """Return an independent `Generator(PCG64)` stream for `(label, index)`."""
        if not label:
            raise ValueError("label must be non-empty")
        if index < 0:
            raise ValueError(f"index must be >= 0, got {index}")
        key_id = (label, index)
        if not allow_repeat and key_id in self._issued:
            raise ValueError(f"RNG stream already spawned for {key_id}")
        self._issued.add(key_id)

        child_ss = np.random.SeedSequence(
            entropy=self._root.entropy,
            spawn_key=(*self._root.spawn_key, *_label_spawn_key(label, index)),
        )
        return np.random.Generator(np.random.PCG64(child_ss))

    def spawn_many(self, label: str, count: int) -> list[np.random.Generator]:
        """Spawn `count` independent `Generator(PCG64)` streams under `label`."""
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        return [self.spawn(label, i) for i in range(count)]
