from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import shutil
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("ragoptimizer.cache")


class StageCache:
    """Content-addressed disk cache for RAG pipeline stages.

    Each cache entry is keyed by::

        sha256(stage_name + param_hash + input_content_hash)

    This means:

    - Same params + same input -> cache hit (reuse result)
    - Changed params OR changed input -> cache miss (recompute)
    """

    def __init__(self, cache_dir: str = ".ragopt_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._hits: int = 0
        self._misses: int = 0

    def _make_key(self, stage_name: str, param_hash: str, input_hash: str) -> str:
        """Produce a deterministic SHA-256 key from the three identity components."""
        raw = f"{stage_name}:{param_hash}:{input_hash}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def _path_for_key(self, key: str) -> Path:
        """Return the filesystem path for a cache key, using a 2-char subdirectory."""
        subdir = self.cache_dir / key[:2]
        subdir.mkdir(exist_ok=True)
        return subdir / f"{key}.pkl"

    def get(self, stage_name: str, param_hash: str, input_hash: str) -> Optional[Any]:
        """Retrieve a cached result, or None on miss/error."""
        key = self._make_key(stage_name, param_hash, input_hash)
        path = self._path_for_key(key)
        if path.exists():
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                self._hits += 1
                logger.debug("Cache HIT: %s [%s]", stage_name, key[:8])
                return data
            except Exception as e:
                logger.warning("Cache read error for %s: %s", key[:8], e)
                return None
        self._misses += 1
        logger.debug("Cache MISS: %s [%s]", stage_name, key[:8])
        return None

    def put(self, stage_name: str, param_hash: str, input_hash: str, data: Any) -> None:
        """Store a result in the cache."""
        key = self._make_key(stage_name, param_hash, input_hash)
        path = self._path_for_key(key)
        try:
            with open(path, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.debug("Cache STORE: %s [%s]", stage_name, key[:8])
        except Exception as e:
            logger.warning("Cache write error for %s: %s", key[:8], e)

    def has(self, stage_name: str, param_hash: str, input_hash: str) -> bool:
        """Check whether a cache entry exists without loading it."""
        key = self._make_key(stage_name, param_hash, input_hash)
        return self._path_for_key(key).exists()

    def clear(self) -> int:
        """Clear all cache entries.

        Returns:
            Number of deleted cache files.
        """
        count = sum(1 for _ in self.cache_dir.rglob("*.pkl"))
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._hits = 0
        self._misses = 0
        logger.info("Cache cleared: %d entries removed", count)
        return count

    def stats(self) -> dict:
        """Return cache statistics."""
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0.0,
            "entries_on_disk": sum(1 for _ in self.cache_dir.rglob("*.pkl")),
            "cache_dir": str(self.cache_dir),
        }

    @staticmethod
    def hash_content(content: Any) -> str:
        """Hash arbitrary content for use as input_hash.

        Supports str, bytes, list, dict, and arbitrary picklable objects.
        Returns a 16-character hex digest.
        """
        if isinstance(content, str):
            return hashlib.sha256(content.encode()).hexdigest()[:16]
        elif isinstance(content, bytes):
            return hashlib.sha256(content).hexdigest()[:16]
        elif isinstance(content, (list, dict)):
            serialized = json.dumps(content, sort_keys=True, default=str)
            return hashlib.sha256(serialized.encode()).hexdigest()[:16]
        else:
            serialized = pickle.dumps(content)
            return hashlib.sha256(serialized).hexdigest()[:16]
