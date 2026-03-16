"""
LLM-as-Judge evaluation metrics for RAG pipelines.

Uses a local Ollama LLM to score answers on dimensions that keyword-based
metrics cannot measure: faithfulness, relevance, correctness, and context
utilization. Each judge class produces a structured JudgeResult with a
normalized 0.0-1.0 score, a categorical verdict, and a reasoning string.

Requires a running Ollama instance (default: http://localhost:11434).
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import urllib.request
import urllib.error

logger = logging.getLogger("ragoptimizer.evaluation.llm_judge")


# ═══════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════

@dataclass
class JudgeResult:
    """Structured result from an LLM judge evaluation."""

    metric: str
    score: float
    verdict: str
    reasoning: str
    raw_response: str
    latency_ms: float


# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════

def _call_ollama(
    prompt: str,
    model: str,
    base_url: str,
    temperature: float = 0.0,
) -> str:
    """Send a prompt to the Ollama generate API and return the response text.

    Retries up to 2 times on failure with a 1-second backoff between attempts.
    Each request has a 30-second timeout.

    Args:
        prompt: The full prompt string to send.
        model: Ollama model name (e.g. ``"llama3.2:3b"``).
        base_url: Ollama server base URL (e.g. ``"http://localhost:11434"``).
        temperature: Sampling temperature. 0.0 for deterministic output.

    Returns:
        The generated text from the model.

    Raises:
        ConnectionError: If all retry attempts fail.
    """
    url = f"{base_url.rstrip('/')}/api/generate"
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }).encode("utf-8")

    last_error: Optional[Exception] = None

    for attempt in range(3):
        if attempt > 0:
            time.sleep(1)
            logger.debug("Retry attempt %d for Ollama call", attempt)

        try:
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body.get("response", "")
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, json.JSONDecodeError) as exc:
            last_error = exc
            logger.warning("Ollama call failed (attempt %d/3): %s", attempt + 1, exc)
        except Exception as exc:
            last_error = exc
            logger.warning("Unexpected error calling Ollama (attempt %d/3): %s", attempt + 1, exc)

    raise ConnectionError(
        f"Failed to reach Ollama at {url} after 3 attempts: {last_error}"
    )


def _parse_json_response(text: str) -> Dict[str, Any]:
    """Extract a JSON object from an LLM response string.

    Tries three strategies in order:
    1. Direct ``json.loads`` on the full text.
    2. Extract JSON from a markdown code block (````` ```json ... ``` ````` or ````` ``` ... ``` `````).
    3. Regex extraction of individual fields (``score``, ``verdict``, ``reasoning``).

    Always returns a dict. If all parsing fails, returns a dict with
    ``score=0.0`` and an error message in ``reasoning``.
    """
    text = text.strip()

    # Strategy 1: direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: extract from markdown code block
    code_block_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if code_block_match:
        try:
            parsed = json.loads(code_block_match.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 2b: find the first { ... } substring
    brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 3: regex extraction of individual fields
    result: Dict[str, Any] = {}

    score_match = re.search(r'"score"\s*:\s*([0-9]*\.?[0-9]+)', text)
    if score_match:
        try:
            result["score"] = float(score_match.group(1))
        except ValueError:
            result["score"] = 0.0
    else:
        result["score"] = 0.0

    verdict_match = re.search(r'"verdict"\s*:\s*"([^"]*)"', text)
    if verdict_match:
        result["verdict"] = verdict_match.group(1)
    else:
        result["verdict"] = "UNKNOWN"

    reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]*)"', text)
    if reasoning_match:
        result["reasoning"] = reasoning_match.group(1)
    else:
        result["reasoning"] = "Could not parse structured reasoning from LLM response"

    return result


def _build_context(chunks: List[Dict[str, Any]], max_chars: int = 6000) -> str:
    """Concatenate chunk texts with ``[Chunk N]`` headers, truncating to *max_chars*.

    Extracts text from each chunk dict by looking for common text keys
    (``text``, ``content``, ``page_content``, ``passage``). Falls back to
    joining all string values.

    Args:
        chunks: List of chunk dicts.
        max_chars: Maximum total character length of the output.

    Returns:
        Formatted context string.
    """
    parts: List[str] = []
    total_len = 0

    for i, chunk in enumerate(chunks, start=1):
        chunk_text = _get_chunk_text(chunk)
        header = f"[Chunk {i}]"
        segment = f"{header}\n{chunk_text}\n"

        if total_len + len(segment) > max_chars:
            remaining = max_chars - total_len
            if remaining > len(header) + 10:
                parts.append(f"{header}\n{chunk_text[:remaining - len(header) - 2]}...")
            break

        parts.append(segment)
        total_len += len(segment)

    return "\n".join(parts)


def _get_chunk_text(chunk: Dict[str, Any]) -> str:
    """Extract the text content from a chunk dict."""
    for key in ("text", "content", "page_content", "passage"):
        if key in chunk:
            return str(chunk[key])
    return " ".join(str(v) for v in chunk.values() if isinstance(v, str))


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert a value to a float clamped to [0.0, 1.0]."""
    try:
        f = float(value)
        return max(0.0, min(1.0, f))
    except (TypeError, ValueError):
        return default


# ═══════════════════════════════════════════════════════════════
# JUDGE CLASSES
# ═══════════════════════════════════════════════════════════════

class FaithfulnessJudge:
    """Scores whether every claim in the answer is supported by the retrieved context.

    A high faithfulness score indicates the answer does not hallucinate
    information beyond what the context provides.
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.base_url = base_url

    def score(self, answer: str, chunks: List[Dict[str, Any]]) -> JudgeResult:
        """Score the faithfulness of *answer* given the retrieved *chunks*.

        Args:
            answer: The generated answer text.
            chunks: List of retrieved chunk dicts.

        Returns:
            A :class:`JudgeResult` with metric ``"faithfulness"``.
        """
        context = _build_context(chunks)

        prompt = (
            "You are an impartial judge evaluating whether an answer is faithful "
            "to the provided context.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"ANSWER:\n{answer}\n\n"
            "For each sentence in the ANSWER, determine if it is SUPPORTED, "
            "PARTIALLY_SUPPORTED, or NOT_SUPPORTED by the context.\n\n"
            "Then output EXACTLY this JSON format (no other text):\n"
            '{"score": <float 0.0-1.0>, "verdict": "<FAITHFUL|PARTIALLY_FAITHFUL|NOT_FAITHFUL>", '
            '"reasoning": "<one sentence>"}\n\n'
            "Scoring guide:\n"
            "- 1.0: Every claim is directly supported by context\n"
            "- 0.5-0.9: Most claims supported, minor unsupported details\n"
            "- 0.0-0.4: Significant claims not supported by context"
        )

        start = time.perf_counter()
        try:
            raw = _call_ollama(prompt, self.model, self.base_url)
        except ConnectionError as exc:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error("Faithfulness judge failed: %s", exc)
            return JudgeResult(
                metric="faithfulness",
                score=0.0,
                verdict="ERROR",
                reasoning=f"LLM unavailable: {exc}",
                raw_response="",
                latency_ms=elapsed,
            )
        elapsed = (time.perf_counter() - start) * 1000

        parsed = _parse_json_response(raw)
        return JudgeResult(
            metric="faithfulness",
            score=_safe_float(parsed.get("score", 0.0)),
            verdict=str(parsed.get("verdict", "UNKNOWN")),
            reasoning=str(parsed.get("reasoning", "No reasoning provided")),
            raw_response=raw,
            latency_ms=elapsed,
        )


class AnswerRelevancyJudge:
    """Scores whether the answer actually addresses the question asked.

    High relevancy means the answer is on-topic and directly responsive
    to the question, without excessive tangential content.
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.base_url = base_url

    def score(self, question: str, answer: str) -> JudgeResult:
        """Score the relevancy of *answer* to the given *question*.

        Args:
            question: The original question.
            answer: The generated answer text.

        Returns:
            A :class:`JudgeResult` with metric ``"answer_relevancy"``.
        """
        prompt = (
            "You are an impartial judge evaluating whether an answer is relevant "
            "to the question.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"ANSWER:\n{answer}\n\n"
            "Output EXACTLY this JSON format (no other text):\n"
            '{"score": <float 0.0-1.0>, "verdict": "<RELEVANT|PARTIALLY_RELEVANT|NOT_RELEVANT>", '
            '"reasoning": "<one sentence>"}\n\n'
            "Scoring guide:\n"
            "- 1.0: Answer directly and completely addresses the question\n"
            "- 0.5-0.9: Answer partially addresses the question or includes irrelevant details\n"
            "- 0.0-0.4: Answer does not address the question or is off-topic"
        )

        start = time.perf_counter()
        try:
            raw = _call_ollama(prompt, self.model, self.base_url)
        except ConnectionError as exc:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error("Answer relevancy judge failed: %s", exc)
            return JudgeResult(
                metric="answer_relevancy",
                score=0.0,
                verdict="ERROR",
                reasoning=f"LLM unavailable: {exc}",
                raw_response="",
                latency_ms=elapsed,
            )
        elapsed = (time.perf_counter() - start) * 1000

        parsed = _parse_json_response(raw)
        return JudgeResult(
            metric="answer_relevancy",
            score=_safe_float(parsed.get("score", 0.0)),
            verdict=str(parsed.get("verdict", "UNKNOWN")),
            reasoning=str(parsed.get("reasoning", "No reasoning provided")),
            raw_response=raw,
            latency_ms=elapsed,
        )


class AnswerCorrectnessJudge:
    """Scores factual correctness of the answer against a ground-truth reference.

    Compares the candidate answer to a known-correct reference answer to
    detect factual errors, omissions, and contradictions.
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.base_url = base_url

    def score(self, question: str, answer: str, reference: str) -> JudgeResult:
        """Score the correctness of *answer* against the *reference* answer.

        Args:
            question: The original question.
            answer: The candidate answer to evaluate.
            reference: The ground-truth reference answer.

        Returns:
            A :class:`JudgeResult` with metric ``"answer_correctness"``.
        """
        prompt = (
            "You are an impartial judge evaluating factual correctness.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"REFERENCE ANSWER (ground truth):\n{reference}\n\n"
            f"CANDIDATE ANSWER:\n{answer}\n\n"
            "Compare the CANDIDATE ANSWER to the REFERENCE ANSWER.\n\n"
            "Output EXACTLY this JSON format (no other text):\n"
            '{"score": <float 0.0-1.0>, "verdict": "<CORRECT|PARTIALLY_CORRECT|INCORRECT>", '
            '"reasoning": "<one sentence>"}\n\n'
            "Scoring guide:\n"
            "- 1.0: All facts match the reference answer\n"
            "- 0.5-0.9: Most facts correct, minor discrepancies\n"
            "- 0.0-0.4: Significant factual errors or contradictions"
        )

        start = time.perf_counter()
        try:
            raw = _call_ollama(prompt, self.model, self.base_url)
        except ConnectionError as exc:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error("Answer correctness judge failed: %s", exc)
            return JudgeResult(
                metric="answer_correctness",
                score=0.0,
                verdict="ERROR",
                reasoning=f"LLM unavailable: {exc}",
                raw_response="",
                latency_ms=elapsed,
            )
        elapsed = (time.perf_counter() - start) * 1000

        parsed = _parse_json_response(raw)
        return JudgeResult(
            metric="answer_correctness",
            score=_safe_float(parsed.get("score", 0.0)),
            verdict=str(parsed.get("verdict", "UNKNOWN")),
            reasoning=str(parsed.get("reasoning", "No reasoning provided")),
            raw_response=raw,
            latency_ms=elapsed,
        )


class ContextUtilizationJudge:
    """Scores how well the answer uses the provided context.

    A high utilization score means the answer synthesizes relevant
    information from the context rather than ignoring it or only
    using a small portion.
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.base_url = base_url

    def score(
        self,
        question: str,
        answer: str,
        chunks: List[Dict[str, Any]],
    ) -> JudgeResult:
        """Score how well *answer* utilizes the retrieved *chunks*.

        Args:
            question: The original question.
            answer: The generated answer text.
            chunks: List of retrieved chunk dicts.

        Returns:
            A :class:`JudgeResult` with metric ``"context_utilization"``.
        """
        context = _build_context(chunks)

        prompt = (
            "You are an impartial judge evaluating how well an answer uses "
            "the provided context.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"ANSWER:\n{answer}\n\n"
            "Output EXACTLY this JSON format (no other text):\n"
            '{"score": <float 0.0-1.0>, "verdict": "<GOOD|MODERATE|POOR>", '
            '"reasoning": "<one sentence>"}\n\n'
            "Scoring guide:\n"
            "- 1.0: Answer synthesizes relevant information from context effectively\n"
            "- 0.5-0.9: Answer uses some context but misses key information\n"
            "- 0.0-0.4: Answer ignores available context or uses it poorly"
        )

        start = time.perf_counter()
        try:
            raw = _call_ollama(prompt, self.model, self.base_url)
        except ConnectionError as exc:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error("Context utilization judge failed: %s", exc)
            return JudgeResult(
                metric="context_utilization",
                score=0.0,
                verdict="ERROR",
                reasoning=f"LLM unavailable: {exc}",
                raw_response="",
                latency_ms=elapsed,
            )
        elapsed = (time.perf_counter() - start) * 1000

        parsed = _parse_json_response(raw)
        return JudgeResult(
            metric="context_utilization",
            score=_safe_float(parsed.get("score", 0.0)),
            verdict=str(parsed.get("verdict", "UNKNOWN")),
            reasoning=str(parsed.get("reasoning", "No reasoning provided")),
            raw_response=raw,
            latency_ms=elapsed,
        )


# ═══════════════════════════════════════════════════════════════
# CONVENIENCE
# ═══════════════════════════════════════════════════════════════

def run_all_judges(
    question: str,
    answer: str,
    reference: str,
    chunks: List[Dict[str, Any]],
    model: str = "llama3.2:3b",
    base_url: str = "http://localhost:11434",
) -> Dict[str, JudgeResult]:
    """Run all four LLM judges and return results keyed by metric name.

    This is a convenience function that instantiates each judge with the
    given *model* and *base_url*, runs them sequentially, and collects
    the results.

    Args:
        question: The original question.
        answer: The generated answer to evaluate.
        reference: The ground-truth reference answer.
        chunks: List of retrieved chunk dicts.
        model: Ollama model name.
        base_url: Ollama server base URL.

    Returns:
        Dict mapping metric names (``"faithfulness"``, ``"answer_relevancy"``,
        ``"answer_correctness"``, ``"context_utilization"``) to their
        :class:`JudgeResult` objects.
    """
    results: Dict[str, JudgeResult] = {}

    faithfulness_judge = FaithfulnessJudge(model=model, base_url=base_url)
    results["faithfulness"] = faithfulness_judge.score(answer, chunks)

    relevancy_judge = AnswerRelevancyJudge(model=model, base_url=base_url)
    results["answer_relevancy"] = relevancy_judge.score(question, answer)

    correctness_judge = AnswerCorrectnessJudge(model=model, base_url=base_url)
    results["answer_correctness"] = correctness_judge.score(question, answer, reference)

    utilization_judge = ContextUtilizationJudge(model=model, base_url=base_url)
    results["context_utilization"] = utilization_judge.score(question, answer, chunks)

    return results
