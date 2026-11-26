"""Persistent conversation memory for one server.

Every entry is one text chunk and one embedding vector. Both are appended to files in the server's memory
folder, so memory survives restarts and two servers with different folders never share anything.

    chunks.jsonl     one JSON object per chunk: id, time, kind, exchange, text
    embeddings.f16   raw float16, one row of `dim` values per chunk, in the same order
    meta.json        which encoder produced the embeddings
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CHUNKS_FILE = "chunks.jsonl"
VECTORS_FILE = "embeddings.f16"
META_FILE = "meta.json"
ARCHIVE_DIR = "archive"


def document_key(text: str, title: str | None = None) -> str:
    """Identity of one document, so that importing the same document twice stores it once."""
    digest = hashlib.sha256(((title or "").strip() + "\x00" + text.strip()).encode("utf-8"))
    return "doc:" + digest.hexdigest()[:28]


def exchange_key(user: str, assistant: str) -> str:
    """Identity of one exchange (a user message and the reply to it), used to store each exchange once."""
    digest = hashlib.sha256((user.strip() + "\x00" + assistant.strip()).encode("utf-8"))
    return digest.hexdigest()[:32]


class MemoryStore:
    """Append-only store of chunks and their embeddings."""

    def __init__(self, directory: str | Path, encoder_name: str, dim: int) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.encoder_name = encoder_name
        self.dim = int(dim)
        self.records: list[dict] = []
        self.keys: set[str] = set()
        self._blocks: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None
        self._check_meta()
        self._load()

    # -- files -----------------------------------------------------------------------------
    def _check_meta(self) -> None:
        path = self.dir / META_FILE
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                meta = json.load(handle)
            if meta.get("dim") != self.dim or meta.get("encoder") != self.encoder_name:
                raise SystemExit(
                    f"The memory in {self.dir} was written with encoder {meta.get('encoder')!r} (dim "
                    f"{meta.get('dim')}), but this server is configured for {self.encoder_name!r} (dim {self.dim}). "
                    "Embeddings from different encoders cannot be mixed: point memory.dir at a new folder, or "
                    "restore the original encoder."
                )
            return
        with path.open("w", encoding="utf-8") as handle:
            json.dump({"format": 1, "encoder": self.encoder_name, "dim": self.dim}, handle, indent=2)
            handle.write("\n")

    def _load(self) -> None:
        records = []
        chunks_path, vectors_path = self.dir / CHUNKS_FILE, self.dir / VECTORS_FILE
        if chunks_path.exists():
            with chunks_path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        break  # a line cut short by a crash; everything after it is dropped below
        row_bytes = self.dim * 2
        rows = vectors_path.stat().st_size // row_bytes if vectors_path.exists() else 0
        count = min(len(records), rows)
        if count != len(records) or (vectors_path.exists() and vectors_path.stat().st_size != count * row_bytes):
            print(
                f"[Memory] {chunks_path.name} has {len(records)} chunks and {vectors_path.name} has {rows} rows; "
                f"keeping the first {count} of each."
            )
            records = records[:count]
            temporary = chunks_path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(temporary, chunks_path)
            if vectors_path.exists():
                with vectors_path.open("r+b") as handle:
                    handle.truncate(count * row_bytes)
        self.records = records
        self.keys = {record["exchange"] for record in records if record.get("exchange")}
        self._blocks, self._matrix = [], None
        if count:
            self._blocks.append(np.fromfile(vectors_path, dtype=np.float16).reshape(count, self.dim))

    # -- reading ---------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.records)

    def has_exchange(self, key: str) -> bool:
        return key in self.keys

    def matrix(self, limit: int = 0) -> np.ndarray:
        """All embeddings as float16 ``[chunks, dim]``; with ``limit`` > 0 only the most recent ``limit``."""
        if self._matrix is None:
            self._matrix = (
                np.concatenate(self._blocks) if self._blocks else np.zeros((0, self.dim), dtype=np.float16)
            )
            self._blocks = [self._matrix] if len(self._matrix) else []
        return self._matrix[-limit:] if limit and limit > 0 else self._matrix

    def recent(self, count: int) -> list[dict]:
        return self.records[-count:] if count > 0 else []

    # -- writing ---------------------------------------------------------------------------
    def add(self, entries: list[dict], vectors: np.ndarray) -> int:
        """Append chunks. ``entries`` carry ``text``, ``kind`` and optionally ``exchange``."""
        if not entries:
            return 0
        vectors = np.ascontiguousarray(vectors, dtype=np.float16)
        if vectors.shape != (len(entries), self.dim):
            raise ValueError(f"Expected embeddings of shape {(len(entries), self.dim)}, got {vectors.shape}.")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        records = [
            {
                "id": len(self.records) + offset,
                "time": now,
                "kind": entry.get("kind", "document"),
                "exchange": entry.get("exchange"),
                "text": entry["text"],
            }
            for offset, entry in enumerate(entries)
        ]
        # Vectors first: a crash between the two writes leaves extra rows, which _load trims.
        with (self.dir / VECTORS_FILE).open("ab") as handle:
            handle.write(vectors.tobytes())
            handle.flush()
            os.fsync(handle.fileno())
        with (self.dir / CHUNKS_FILE).open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.records.extend(records)
        self.keys.update(record["exchange"] for record in records if record.get("exchange"))
        self._blocks.append(vectors)
        self._matrix = None
        return len(records)

    def clear(self) -> str | None:
        """Empty the memory. The old files are moved to ``archive/<time>/`` rather than deleted."""
        if not self.records:
            return None
        target = self.dir / ARCHIVE_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
        target.mkdir(parents=True, exist_ok=True)
        for name in (CHUNKS_FILE, VECTORS_FILE):
            if (self.dir / name).exists():
                shutil.move(str(self.dir / name), str(target / name))
        self.records, self.keys, self._blocks, self._matrix = [], set(), [], None
        return str(target)
