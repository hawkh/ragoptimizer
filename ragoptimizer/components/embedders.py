from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

import numpy as np
import requests
from tqdm import tqdm

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")


class OllamaEmbedder(BaseComponent):
    """Generate embeddings via a local Ollama server.

    Sends each text to the ``/api/embeddings`` endpoint, L2-normalises
    the resulting vectors, and returns a ``float32`` numpy array of
    shape ``(N, dim)``.

    Embeddings for individual texts are cached in memory via
    ``functools.lru_cache`` (keyed on the text content) so repeated
    calls with the same strings are free.
    """

    _MAX_RETRIES = 3
    _BACKOFF_BASE = 1.0  # seconds

    def __init__(
        self,
        model: str = "nomic-embed-text",
        batch_size: int = 32,
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.base_url = base_url.rstrip("/")

        # Simple dict-based cache (text → embedding list)
        self._cache: Dict[str, List[float]] = {}
        self._cache_hits = 0
        self._cache_misses = 0

    # ------------------------------------------------------------------
    # BaseComponent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "OllamaEmbedder"

    def get_params(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "batch_size": self.batch_size,
            "base_url": self.base_url,
        }

    def set_params(self, **params: Any) -> None:
        if "model" in params:
            self.model = str(params["model"])
            # Invalidate cache when model changes
            self._cache.clear()
        if "batch_size" in params:
            self.batch_size = int(params["batch_size"])
        if "base_url" in params:
            self.base_url = str(params["base_url"]).rstrip("/")

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def __call__(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts via Ollama.

        Parameters
        ----------
        texts:
            Strings to embed.

        Returns
        -------
        np.ndarray
            Float32 array of shape ``(len(texts), dim)``, L2-normalised.
        """
        if not texts:
            return np.empty((0, 768), dtype=np.float32)

        texts = [t if t.strip() else "empty" for t in texts]

        embeddings: List[List[float]] = []

        for i in tqdm(range(0, len(texts), self.batch_size),
                       desc="Embedding", unit="batch"):
            batch = texts[i: i + self.batch_size]
            for text in batch:
                embeddings.append(self._embed_single(text))

        total = self._cache_hits + self._cache_misses
        if total > 0:
            hit_rate = self._cache_hits / total * 100
            logger.info(
                "OllamaEmbedder: cache hit rate %.1f%% (%d/%d)",
                hit_rate, self._cache_hits, total,
            )

        arr = np.array(embeddings, dtype=np.float32)
        # L2-normalise for cosine similarity
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = arr / norms
        return arr

    def _embed_single(self, text: str) -> List[float]:
        """Embed a single text string, using cache when possible."""
        if text in self._cache:
            self._cache_hits += 1
            return self._cache[text]

        self._cache_misses += 1
        embedding = self._request_embedding(text)
        self._cache[text] = embedding
        return embedding

    def _request_embedding(self, text: str) -> List[float]:
        """POST to Ollama with exponential backoff on failure."""
        url = f"{self.base_url}/api/embeddings"
        payload = {"model": self.model, "prompt": text}

        last_exc: Exception | None = None
        for attempt in range(self._MAX_RETRIES):
            try:
                resp = requests.post(url, json=payload, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                return data["embedding"]
            except (requests.RequestException, KeyError) as exc:
                last_exc = exc
                wait = self._BACKOFF_BASE * (2 ** attempt)
                logger.warning(
                    "OllamaEmbedder: attempt %d/%d failed (%s), "
                    "retrying in %.1fs",
                    attempt + 1, self._MAX_RETRIES, exc, wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"OllamaEmbedder: failed to embed text after "
            f"{self._MAX_RETRIES} attempts: {last_exc}"
        )
