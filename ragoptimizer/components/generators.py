from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List

import requests

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")


class OllamaGenerator(BaseComponent):
    """Generate text responses via a local Ollama chat endpoint.

    Streams the response from ``/api/chat`` and collects the full text.
    Includes retry logic with exponential backoff.
    """

    _MAX_RETRIES = 3
    _BACKOFF_BASE = 1.0  # seconds

    def __init__(
        self,
        model: str = "llama3.2:3b",
        temperature: float = 0.1,
        max_tokens: int = 512,
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_url = base_url.rstrip("/")

    # ------------------------------------------------------------------
    # BaseComponent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "OllamaGenerator"

    def get_params(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "base_url": self.base_url,
        }

    def set_params(self, **params: Any) -> None:
        if "model" in params:
            self.model = str(params["model"])
        if "temperature" in params:
            self.temperature = float(params["temperature"])
        if "max_tokens" in params:
            self.max_tokens = int(params["max_tokens"])
        if "base_url" in params:
            self.base_url = str(params["base_url"]).rstrip("/")

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def __call__(self, messages: List[Dict]) -> str:
        """Send messages to Ollama and return the generated response.

        Parameters
        ----------
        messages:
            Chat messages in OpenAI-style format:
            ``[{"role": "system"|"user"|"assistant", "content": "..."}]``

        Returns
        -------
        str
            The model's complete response text.
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

        last_exc: Exception | None = None
        for attempt in range(self._MAX_RETRIES):
            try:
                return self._stream_response(url, payload)
            except (requests.RequestException, json.JSONDecodeError, KeyError) as exc:
                last_exc = exc
                wait = self._BACKOFF_BASE * (2 ** attempt)
                logger.warning(
                    "OllamaGenerator: attempt %d/%d failed (%s), "
                    "retrying in %.1fs",
                    attempt + 1, self._MAX_RETRIES, exc, wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"OllamaGenerator: failed after {self._MAX_RETRIES} attempts: "
            f"{last_exc}"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _stream_response(self, url: str, payload: Dict) -> str:
        """POST to Ollama with streaming and collect the full response."""
        t0 = time.perf_counter()

        with requests.post(url, json=payload, stream=True, timeout=300) as resp:
            resp.raise_for_status()

            parts: List[str] = []
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                message = chunk.get("message", {})
                content = message.get("content", "")
                if content:
                    parts.append(content)

                # Ollama signals end-of-stream with "done": true
                if chunk.get("done", False):
                    break

        elapsed = time.perf_counter() - t0
        full_text = "".join(parts)
        logger.info(
            "OllamaGenerator: generated %d chars in %.2fs (model=%s)",
            len(full_text), elapsed, self.model,
        )
        return full_text
