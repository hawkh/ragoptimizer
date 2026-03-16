from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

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


# ======================================================================
# BitNet Generator (Microsoft 1-bit LLM)
# ======================================================================

class BitNetGenerator(BaseComponent):
    """Generate text using Microsoft's BitNet b1.58 1-bit LLM.

    BitNet (BitNet b1.58) is Microsoft's native 1-bit LLM that uses
    ternary weights {-1, 0, +1} for extreme efficiency:
    - Runs on CPU at ~48 tokens/sec
    - Uses only ~400MB memory for 2B model
    - Outperforms full-precision models on many tasks

    This generator uses BitNet via Ollama (if available) or via
    the official bitnet.cpp inference framework.

    Reference: "BitNet: Scaling 1-bit Transformers for Large Language Models"
    """

    _MAX_RETRIES = 3
    _BACKOFF_BASE = 1.0

    def __init__(
        self,
        model: str = "bitnet_b1_58-large",
        temperature: float = 0.0,  # BitNet works best with low temp
        max_tokens: int = 512,
        base_url: str = "http://localhost:11434",
        use_bitnet_cpp: bool = False,
        bitnet_cpp_path: Optional[str] = None,
    ) -> None:
        """
        Args:
            model: BitNet model name. Options:
                - "bitnet_b1_58-large" (2B parameters, 400MB)
                - "bitnet_b1_58-3b" (3B variant)
            temperature: Sampling temperature (0.0 recommended for BitNet).
            max_tokens: Maximum tokens to generate.
            base_url: Ollama API base URL.
            use_bitnet_cpp: Use bitnet.cpp directly instead of Ollama.
            bitnet_cpp_path: Path to bitnet.cpp binary if using directly.
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_url = base_url.rstrip("/")
        self.use_bitnet_cpp = use_bitnet_cpp
        self.bitnet_cpp_path = bitnet_cpp_path or "./bitnet.cpp/main"

    @property
    def name(self) -> str:
        return "BitNetGenerator"

    def get_params(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "use_bitnet_cpp": self.use_bitnet_cpp,
        }

    def set_params(self, **params: Any) -> None:
        if "model" in params:
            self.model = str(params["model"])
        if "temperature" in params:
            self.temperature = float(params["temperature"])
        if "max_tokens" in params:
            self.max_tokens = int(params["max_tokens"])
        if "use_bitnet_cpp" in params:
            self.use_bitnet_cpp = bool(params["use_bitnet_cpp"])

    def __call__(self, messages: List[Dict]) -> str:
        """Generate text using BitNet.

        Args:
            messages: Chat messages in standard format.

        Returns:
            Generated response text.
        """
        if self.use_bitnet_cpp:
            return self._generate_bitnet_cpp(messages)
        else:
            return self._generate_ollama(messages)

    def _generate_ollama(self, messages: List[Dict]) -> str:
        """Generate via Ollama (if BitNet model is available)."""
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

        last_exc = None
        for attempt in range(self._MAX_RETRIES):
            try:
                return self._stream_response(url, payload)
            except Exception as exc:
                last_exc = exc
                wait = self._BACKOFF_BASE * (2 ** attempt)
                logger.warning(
                    "BitNetGenerator (Ollama): attempt %d/%d failed: %s",
                    attempt + 1, self._MAX_RETRIES, exc,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"BitNetGenerator via Ollama failed after {self._MAX_RETRIES} attempts: {last_exc}"
        )

    def _generate_bitnet_cpp(self, messages: List[Dict]) -> str:
        """Generate using bitnet.cpp inference framework.

        This requires the bitnet.cpp repository cloned and built locally.
        Example:
            git clone https://github.com/microsoft/BitNet
            cd BitNet && python -m pip install -e .
        """
        import subprocess

        # Convert messages to prompt format
        prompt = self._messages_to_prompt(messages)

        try:
            result = subprocess.run(
                [
                    self.bitnet_cpp_path,
                    "-m", f"models/{self.model}.gguf",
                    "-p", prompt,
                    "-n", str(self.max_tokens),
                    "--temp", str(self.temperature),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )

            if result.returncode != 0:
                raise RuntimeError(f"bitnet.cpp failed: {result.stderr}")

            output = result.stdout.strip()
            logger.info(
                "BitNetGenerator (bitnet.cpp): generated %d chars",
                len(output),
            )
            return output

        except subprocess.TimeoutExpired:
            raise RuntimeError("BitNet generation timed out after 120s")
        except FileNotFoundError:
            raise RuntimeError(
                f"bitnet.cpp not found at {self.bitnet_cpp_path}. "
                "Install from https://github.com/microsoft/BitNet"
            )

    def _stream_response(self, url: str, payload: Dict) -> str:
        """Stream response from Ollama API."""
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
                if chunk.get("done", False):
                    break

        elapsed = time.perf_counter() - t0
        full_text = "".join(parts)
        logger.info(
            "BitNetGenerator: generated %d chars in %.2fs (model=%s)",
            len(full_text), elapsed, self.model,
        )
        return full_text

    def _messages_to_prompt(self, messages: List[Dict]) -> str:
        """Convert chat messages to completion prompt."""
        prompt_parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                prompt_parts.append(f"System: {content}")
            elif role == "user":
                prompt_parts.append(f"User: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")
        prompt_parts.append("Assistant:")
        return "\n".join(prompt_parts)
