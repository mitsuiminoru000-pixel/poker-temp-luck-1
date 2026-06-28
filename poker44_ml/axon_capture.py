"""Capture of REAL active validator traffic (axon data).

The validator's live queries are the canonical eval distribution — which differs
from the static training benchmark. This module persists every incoming query
(chunks + the model's scores, never any labels — the miner never receives them)
so the live distribution can be monitored and the model adapted to it.

Honest by construction: it records only this node's own received inputs and its
own outputs. No validator-private labels are involved.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional


def chunk_fingerprint(chunk: List[Dict[str, Any]]) -> str:
    """Stable content hash of a chunk (for dedup / drift monitoring only)."""
    try:
        payload = json.dumps(chunk, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:  # noqa: BLE001
        payload = repr(chunk)
    return hashlib.sha256(payload.encode("utf-8", "ignore")).hexdigest()[:16]


class AxonCapture:
    """Thread-safe logger + rolling score buffer for live calibration."""

    def __init__(
        self,
        data_dir: Path,
        *,
        buffer_size: int = 8000,
        flush_every: int = 1,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.data_dir / "queries.jsonl"
        self.buffer_path = self.data_dir / "score_buffer.json"
        self._scores: Deque[float] = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._n_queries = 0
        self._n_chunks = 0
        self._flush_every = max(1, flush_every)
        self._load_buffer()

    def _load_buffer(self) -> None:
        if self.buffer_path.exists():
            try:
                data = json.loads(self.buffer_path.read_text())
                for s in data.get("scores", []):
                    self._scores.append(float(s))
                self._n_queries = int(data.get("n_queries", 0))
                self._n_chunks = int(data.get("n_chunks", 0))
            except Exception:  # noqa: BLE001
                pass

    def record(
        self,
        chunks: List[List[Dict[str, Any]]],
        raw_scores: List[float],
        final_scores: List[float],
        *,
        validator_hotkey: Optional[str] = None,
    ) -> None:
        ts = time.time()
        line = {
            "ts": round(ts, 3),
            "validator": validator_hotkey or "",
            "n_chunks": len(chunks),
            "hands_per_chunk": [len(c) for c in chunks],
            "chunk_fp": [chunk_fingerprint(c) for c in chunks],
            "raw_scores": [round(float(s), 6) for s in raw_scores],
            "final_scores": [round(float(s), 6) for s in final_scores],
        }
        with self._lock:
            self._n_queries += 1
            self._n_chunks += len(chunks)
            for s in raw_scores:
                self._scores.append(float(s))
            try:
                with self.jsonl_path.open("a") as fh:
                    fh.write(json.dumps(line) + "\n")
            except Exception:  # noqa: BLE001
                pass
            if self._n_queries % self._flush_every == 0:
                self._flush_buffer_locked()

    def _flush_buffer_locked(self) -> None:
        try:
            self.buffer_path.write_text(json.dumps({
                "scores": list(self._scores),
                "n_queries": self._n_queries,
                "n_chunks": self._n_chunks,
                "updated": round(time.time(), 1),
            }))
        except Exception:  # noqa: BLE001
            pass

    def scores_snapshot(self) -> List[float]:
        with self._lock:
            return list(self._scores)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"n_queries": self._n_queries, "n_chunks": self._n_chunks,
                    "buffered_scores": len(self._scores)}
