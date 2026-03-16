"""
Automatic QA pair generation from document chunks.

Generates three types of questions:
1. FACTOID — direct fact extraction ("What is X?", "Define Y")
2. REASONING — requires inference ("Why does X cause Y?", "How does X relate to Y?")
3. MULTI_HOP — requires combining info from multiple chunks ("Compare X and Y")

Usage:
    generator = QAGenerator(model="llama3.2:3b")
    dataset = generator.generate(chunks, n_pairs=50)
    dataset.to_jsonl("generated_qa.jsonl")
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests

from .dataset import QADataset, QAPair

logger = logging.getLogger("ragoptimizer.evaluation.qa_generator")


@dataclass
class GenerationConfig:
    """Configuration for QA generation."""
    n_pairs: int = 50                    # total pairs to generate
    factoid_ratio: float = 0.5           # 50% factoid questions
    reasoning_ratio: float = 0.3         # 30% reasoning questions
    multi_hop_ratio: float = 0.2         # 20% multi-hop questions
    max_retries: int = 2                 # retries per chunk if LLM fails
    min_answer_words: int = 3            # reject answers shorter than this
    max_answer_words: int = 100          # reject answers longer than this
    temperature: float = 0.7             # higher temp for diversity
    seed: int = 42                       # for reproducible chunk sampling


def _call_ollama(prompt: str, model: str, base_url: str, temperature: float = 0.7) -> Optional[str]:
    """Call Ollama generate API. Returns response text or None on failure."""
    for attempt in range(3):
        try:
            resp = requests.post(
                f"{base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": temperature},
                },
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json().get("response", "")
        except Exception as e:
            logger.warning("Ollama call failed (attempt %d): %s", attempt + 1, e)
            if attempt < 2:
                time.sleep(1)
    return None


def _parse_qa_json(text: str) -> Optional[Dict]:
    """
    Parse QA JSON from LLM response. Tries multiple strategies:
    1. Direct json.loads
    2. Extract from markdown code block
    3. Find JSON-like object anywhere in text
    4. Regex extraction of question and answer fields
    """
    if not text:
        return None

    # Strategy 1: direct parse
    try:
        obj = json.loads(text.strip())
        if "question" in obj and "answer" in obj:
            return obj
    except json.JSONDecodeError:
        pass

    # Strategy 2: extract from code block
    code_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if code_match:
        try:
            obj = json.loads(code_match.group(1))
            if "question" in obj and "answer" in obj:
                return obj
        except json.JSONDecodeError:
            pass

    # Strategy 3: find JSON-like object anywhere
    json_match = re.search(r'\{[^{}]*"question"[^{}]*"answer"[^{}]*\}', text, re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            return obj
        except json.JSONDecodeError:
            pass

    # Strategy 4: regex extraction
    q_match = re.search(r'"question"\s*:\s*"([^"]+)"', text)
    a_match = re.search(r'"answer"\s*:\s*"([^"]+)"', text)
    if q_match and a_match:
        return {"question": q_match.group(1), "answer": a_match.group(1)}

    return None


FACTOID_PROMPT = """You are a question generator for educational assessment.

Given this text passage, generate ONE factoid question and its answer.
The question should ask about a specific fact, definition, or detail directly stated in the text.

TEXT:
{chunk_text}

Output EXACTLY this JSON format (no other text):
{{"question": "your question here", "answer": "the answer from the text"}}

Rules:
- Question must be answerable ONLY from the given text
- Answer must use information directly from the text (not your knowledge)
- Answer should be 1-3 sentences
- Do not ask about page numbers or formatting"""

REASONING_PROMPT = """You are a question generator for educational assessment.

Given this text passage, generate ONE reasoning question and its answer.
The question should require understanding WHY or HOW something works, not just recall.

TEXT:
{chunk_text}

Output EXACTLY this JSON format (no other text):
{{"question": "your why/how question here", "answer": "the explanation from the text"}}

Rules:
- Question must start with Why, How, or Explain
- Answer must be derivable from the text
- Answer should explain a process, cause, or relationship
- Answer should be 2-4 sentences"""

MULTI_HOP_PROMPT = """You are a question generator for educational assessment.

Given these TWO text passages, generate ONE question that requires information from BOTH passages to answer.

PASSAGE 1:
{chunk_text_1}

PASSAGE 2:
{chunk_text_2}

Output EXACTLY this JSON format (no other text):
{{"question": "your question requiring both passages", "answer": "answer combining both passages"}}

Rules:
- The answer MUST require information from both passages
- Question should compare, contrast, or connect the two topics
- Answer should be 2-4 sentences"""


class QAGenerator:
    """
    Generates QA evaluation pairs from document chunks using an LLM.

    Usage:
        gen = QAGenerator(model="llama3.2:3b")
        dataset = gen.generate(chunks, n_pairs=50)
        dataset.to_jsonl("qa_pairs.jsonl")
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        config: Optional[GenerationConfig] = None,
    ):
        self.model = model
        self.base_url = base_url
        self.config = config or GenerationConfig()

    def _get_chunk_text(self, chunk: Dict) -> str:
        """Extract text from chunk dict."""
        for key in ("text", "content", "page_content"):
            if key in chunk:
                return str(chunk[key])
        return ""

    def _validate_pair(self, qa: Dict) -> bool:
        """Validate a generated QA pair meets quality thresholds."""
        q = qa.get("question", "").strip()
        a = qa.get("answer", "").strip()
        if not q or not a:
            return False
        if not q.endswith("?"):
            return False
        a_words = len(a.split())
        if a_words < self.config.min_answer_words:
            return False
        if a_words > self.config.max_answer_words:
            return False
        # Reject if answer is just repeating the question
        q_words = set(q.lower().split())
        a_words_set = set(a.lower().split())
        if len(q_words) > 3 and q_words == a_words_set:
            return False
        return True

    def _generate_factoid(self, chunk: Dict) -> Optional[QAPair]:
        """Generate one factoid QA pair from a chunk."""
        text = self._get_chunk_text(chunk)
        if len(text.split()) < 20:
            return None

        prompt = FACTOID_PROMPT.format(chunk_text=text[:2000])
        response = _call_ollama(prompt, self.model, self.base_url, self.config.temperature)
        qa = _parse_qa_json(response)

        if qa and self._validate_pair(qa):
            return QAPair(
                question=qa["question"],
                answer=qa["answer"],
                page=chunk.get("page"),
                section=chunk.get("section"),
                metadata={"type": "factoid", "source_chunk_id": chunk.get("id", "")},
            )
        return None

    def _generate_reasoning(self, chunk: Dict) -> Optional[QAPair]:
        """Generate one reasoning QA pair from a chunk."""
        text = self._get_chunk_text(chunk)
        if len(text.split()) < 30:
            return None

        prompt = REASONING_PROMPT.format(chunk_text=text[:2000])
        response = _call_ollama(prompt, self.model, self.base_url, self.config.temperature)
        qa = _parse_qa_json(response)

        if qa and self._validate_pair(qa):
            return QAPair(
                question=qa["question"],
                answer=qa["answer"],
                page=chunk.get("page"),
                section=chunk.get("section"),
                metadata={"type": "reasoning", "source_chunk_id": chunk.get("id", "")},
            )
        return None

    def _generate_multi_hop(self, chunk1: Dict, chunk2: Dict) -> Optional[QAPair]:
        """Generate one multi-hop QA pair from two chunks."""
        text1 = self._get_chunk_text(chunk1)
        text2 = self._get_chunk_text(chunk2)
        if len(text1.split()) < 20 or len(text2.split()) < 20:
            return None

        prompt = MULTI_HOP_PROMPT.format(
            chunk_text_1=text1[:1500],
            chunk_text_2=text2[:1500],
        )
        response = _call_ollama(prompt, self.model, self.base_url, self.config.temperature)
        qa = _parse_qa_json(response)

        if qa and self._validate_pair(qa):
            return QAPair(
                question=qa["question"],
                answer=qa["answer"],
                metadata={
                    "type": "multi_hop",
                    "source_chunk_ids": [chunk1.get("id", ""), chunk2.get("id", "")],
                },
            )
        return None

    def generate(self, chunks: List[Dict], n_pairs: Optional[int] = None, verbose: bool = True) -> QADataset:
        """
        Generate QA pairs from document chunks.

        Args:
            chunks: Parsed document chunks (each must have 'text' key)
            n_pairs: Number of pairs to generate (overrides config)
            verbose: Show progress

        Returns:
            QADataset with generated pairs
        """
        n = n_pairs or self.config.n_pairs
        n_factoid = int(n * self.config.factoid_ratio)
        n_reasoning = int(n * self.config.reasoning_ratio)
        n_multi_hop = n - n_factoid - n_reasoning

        rng = random.Random(self.config.seed)
        valid_chunks = [c for c in chunks if len(self._get_chunk_text(c).split()) >= 20]

        if not valid_chunks:
            logger.warning("No chunks with >= 20 words — cannot generate QA pairs")
            return QADataset(pairs=[], name="generated_empty")

        logger.info(
            "Generating %d QA pairs (%d factoid, %d reasoning, %d multi-hop) from %d chunks",
            n, n_factoid, n_reasoning, n_multi_hop, len(valid_chunks),
        )

        pairs: List[QAPair] = []
        failed = 0

        # Use tqdm if available
        try:
            from tqdm import tqdm
            progress = tqdm(total=n, desc="Generating QA", disable=not verbose)
        except ImportError:
            progress = None

        # Generate factoid questions
        sampled = [valid_chunks[i % len(valid_chunks)] for i in rng.sample(range(len(valid_chunks) * 3), min(n_factoid * 2, len(valid_chunks) * 3))]
        for chunk in sampled:
            if len(pairs) >= n_factoid:
                break
            for attempt in range(self.config.max_retries + 1):
                pair = self._generate_factoid(chunk)
                if pair:
                    pairs.append(pair)
                    if progress:
                        progress.update(1)
                    break
            else:
                failed += 1

        # Generate reasoning questions
        sampled = [valid_chunks[i % len(valid_chunks)] for i in rng.sample(range(len(valid_chunks) * 3), min(n_reasoning * 2, len(valid_chunks) * 3))]
        for chunk in sampled:
            if len([p for p in pairs if p.metadata.get("type") == "reasoning"]) >= n_reasoning:
                break
            for attempt in range(self.config.max_retries + 1):
                pair = self._generate_reasoning(chunk)
                if pair:
                    pairs.append(pair)
                    if progress:
                        progress.update(1)
                    break
            else:
                failed += 1

        # Generate multi-hop questions
        if len(valid_chunks) >= 2:
            for _ in range(n_multi_hop * 2):
                if len([p for p in pairs if p.metadata.get("type") == "multi_hop"]) >= n_multi_hop:
                    break
                c1, c2 = rng.sample(valid_chunks, 2)
                pair = self._generate_multi_hop(c1, c2)
                if pair:
                    pairs.append(pair)
                    if progress:
                        progress.update(1)
                else:
                    failed += 1

        if progress:
            progress.close()

        logger.info("Generated %d pairs (%d failed attempts)", len(pairs), failed)

        return QADataset(pairs=pairs, name="generated")

    def generate_from_text(self, text: str, n_pairs: int = 10) -> QADataset:
        """Convenience: generate QA pairs from raw text (auto-chunks into paragraphs)."""
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip().split()) >= 20]
        chunks = [{"text": p, "id": f"para_{i}"} for i, p in enumerate(paragraphs)]
        return self.generate(chunks, n_pairs=n_pairs)
