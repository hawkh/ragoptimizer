from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Dict, List, Tuple

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")


# ======================================================================
# Private helper — recursive character text splitter
# ======================================================================

class _RecursiveTextSplitter:
    """Pure-Python recursive character text splitter.

    Attempts to split on the highest-priority separator first (e.g.
    paragraph break), falling back to finer separators when individual
    pieces are still too large.  After splitting, adjacent pieces are
    merged back together respecting ``chunk_size`` and ``chunk_overlap``.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 80,
        separators: List[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        """Split *text* into chunks of at most ``chunk_size`` characters."""
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        sep = ""
        rest = separators
        for i, s in enumerate(separators):
            if s == "" or s in text:
                sep = s
                rest = separators[i + 1:]
                break

        pieces = text.split(sep) if sep else list(text)

        good: List[str] = []
        for p in pieces:
            if not p.strip():
                continue
            if len(p) <= self.chunk_size:
                good.append(p)
            else:
                good.extend(self._split(p, rest))

        return self._merge(good, sep)

    def _merge(self, splits: List[str], sep: str) -> List[str]:
        chunks: List[str] = []
        current: List[str] = []
        cur_len = 0

        for piece in splits:
            added = (len(sep) if current else 0) + len(piece)
            if cur_len + added > self.chunk_size and current:
                chunks.append(sep.join(current).strip())
                # Keep tail pieces as overlap
                overlap: List[str] = []
                olen = 0
                for p in reversed(current):
                    if olen + len(p) + len(sep) <= self.chunk_overlap:
                        overlap.insert(0, p)
                        olen += len(p) + len(sep)
                    else:
                        break
                current = overlap
                cur_len = olen
            current.append(piece)
            cur_len += added

        if current:
            chunks.append(sep.join(current).strip())

        return [c for c in chunks if c]


# ======================================================================
# Helper — build a chunk dict
# ======================================================================

def _make_chunk(
    text: str,
    page: int,
    chapter: str,
    section: str,
    source_type: str,
    parent_id: str | None = None,
) -> Dict[str, Any]:
    cid = str(uuid.uuid4())
    return {
        "chunk_id": cid,
        "parent_id": parent_id or cid,
        "text": text,
        "page": page,
        "chapter": chapter,
        "section": section,
        "source_type": source_type,
    }


# ======================================================================
# FixedChunker
# ======================================================================

class FixedChunker(BaseComponent):
    """Split parser elements into fixed-size character chunks.

    Tables are kept as atomic chunks (never split).  Text elements are
    split using a recursive character splitter with configurable
    ``chunk_size`` and ``chunk_overlap``.  No parent-child distinction
    is made — every chunk's ``parent_id`` equals its own ``chunk_id``.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 80) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @property
    def name(self) -> str:
        return "fixed_chunker"

    def get_params(self) -> Dict[str, Any]:
        return {"chunk_size": self.chunk_size, "chunk_overlap": self.chunk_overlap}

    def set_params(self, **params: Any) -> None:
        if "chunk_size" in params:
            self.chunk_size = int(params["chunk_size"])
        if "chunk_overlap" in params:
            self.chunk_overlap = int(params["chunk_overlap"])

    def __call__(
        self, elements: List[Dict],
    ) -> Tuple[List[Dict], Dict[str, str]]:
        """Chunk parser elements.

        Parameters
        ----------
        elements:
            Output of a parser (list of element dicts).

        Returns
        -------
        (child_chunks, parent_store)
            ``child_chunks`` is a flat list of chunk dicts.
            ``parent_store`` maps ``parent_id`` to full parent text
            (identical to child text for this chunker).
        """
        splitter = _RecursiveTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        chunks: List[Dict] = []
        parent_store: Dict[str, str] = {}

        for elem in elements:
            page = elem.get("page", 0)
            chapter = elem.get("chapter", "")
            section = elem.get("section", "")
            source_type = elem.get("type", "text")
            text = elem.get("text", "")

            if not text.strip():
                continue

            if source_type == "table":
                chunk = _make_chunk(text, page, chapter, section, source_type)
                chunks.append(chunk)
                parent_store[chunk["chunk_id"]] = text
                continue

            parts = splitter.split_text(text)
            for part in parts:
                chunk = _make_chunk(part, page, chapter, section, source_type)
                chunks.append(chunk)
                parent_store[chunk["chunk_id"]] = part

        logger.info("FixedChunker: produced %d chunks", len(chunks))
        return chunks, parent_store


# ======================================================================
# SentenceChunker
# ======================================================================

class SentenceChunker(BaseComponent):
    """Split parser elements on sentence boundaries.

    Sentences are detected by splitting on ``'. '``, ``'? '``,
    ``'! '``, and ``'\\n'``.  Adjacent sentences are merged until
    ``chunk_size`` is reached.  A configurable ``chunk_overlap``
    specifies how many trailing *sentences* to carry into the next
    chunk (default 1).

    Tables are kept atomic.
    """

    _SENTENCE_RE = re.compile(r"(?<=[.?!])\s+|\n")

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 1) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap  # in sentences

    @property
    def name(self) -> str:
        return "sentence_chunker"

    def get_params(self) -> Dict[str, Any]:
        return {"chunk_size": self.chunk_size, "chunk_overlap": self.chunk_overlap}

    def set_params(self, **params: Any) -> None:
        if "chunk_size" in params:
            self.chunk_size = int(params["chunk_size"])
        if "chunk_overlap" in params:
            self.chunk_overlap = int(params["chunk_overlap"])

    def __call__(
        self, elements: List[Dict],
    ) -> Tuple[List[Dict], Dict[str, str]]:
        """Chunk parser elements on sentence boundaries.

        Returns
        -------
        (child_chunks, parent_store)
        """
        chunks: List[Dict] = []
        parent_store: Dict[str, str] = {}

        for elem in elements:
            page = elem.get("page", 0)
            chapter = elem.get("chapter", "")
            section = elem.get("section", "")
            source_type = elem.get("type", "text")
            text = elem.get("text", "")

            if not text.strip():
                continue

            if source_type == "table":
                chunk = _make_chunk(text, page, chapter, section, source_type)
                chunks.append(chunk)
                parent_store[chunk["chunk_id"]] = text
                continue

            sentences = self._split_sentences(text)
            if not sentences:
                continue

            merged = self._merge_sentences(sentences)
            for part in merged:
                chunk = _make_chunk(part, page, chapter, section, source_type)
                chunks.append(chunk)
                parent_store[chunk["chunk_id"]] = part

        logger.info("SentenceChunker: produced %d chunks", len(chunks))
        return chunks, parent_store

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentence-like segments."""
        raw = self._SENTENCE_RE.split(text)
        return [s.strip() for s in raw if s.strip()]

    def _merge_sentences(self, sentences: List[str]) -> List[str]:
        """Merge sentences into chunks respecting chunk_size."""
        chunks: List[str] = []
        current: List[str] = []
        cur_len = 0

        for sent in sentences:
            added = (1 if current else 0) + len(sent)
            if cur_len + added > self.chunk_size and current:
                chunks.append(" ".join(current))
                # Sentence-level overlap
                overlap_count = min(self.chunk_overlap, len(current))
                current = current[-overlap_count:] if overlap_count > 0 else []
                cur_len = sum(len(s) for s in current) + max(0, len(current) - 1)
            current.append(sent)
            cur_len += added

        if current:
            chunks.append(" ".join(current))
        return [c for c in chunks if c]


# ======================================================================
# ParentChildChunker
# ======================================================================

class ParentChildChunker(BaseComponent):
    """Two-level chunking: large *parent* windows contain smaller *child* chunks.

    Text is first split into parent windows of ``parent_chunk_size``
    characters.  Each parent is then further split into child chunks of
    ``chunk_size`` characters with ``chunk_overlap`` overlap.  Children
    reference their parent via ``parent_id``, enabling parent-expansion
    during retrieval for richer context.

    Tables are atomic — the parent *is* the child.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 80,
        parent_chunk_size: int = 1500,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.parent_chunk_size = parent_chunk_size

    @property
    def name(self) -> str:
        return "parent_child_chunker"

    def get_params(self) -> Dict[str, Any]:
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "parent_chunk_size": self.parent_chunk_size,
        }

    def set_params(self, **params: Any) -> None:
        if "chunk_size" in params:
            self.chunk_size = int(params["chunk_size"])
        if "chunk_overlap" in params:
            self.chunk_overlap = int(params["chunk_overlap"])
        if "parent_chunk_size" in params:
            self.parent_chunk_size = int(params["parent_chunk_size"])

    def __call__(
        self, elements: List[Dict],
    ) -> Tuple[List[Dict], Dict[str, str]]:
        """Chunk parser elements into parent-child pairs.

        Returns
        -------
        (child_chunks, parent_store)
            ``parent_store`` maps ``parent_id`` → full parent text.
            Each child chunk's ``parent_id`` references into this store.
        """
        parent_splitter = _RecursiveTextSplitter(
            chunk_size=self.parent_chunk_size,
            chunk_overlap=0,
        )
        child_splitter = _RecursiveTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        chunks: List[Dict] = []
        parent_store: Dict[str, str] = {}

        for elem in elements:
            page = elem.get("page", 0)
            chapter = elem.get("chapter", "")
            section = elem.get("section", "")
            source_type = elem.get("type", "text")
            text = elem.get("text", "")

            if not text.strip():
                continue

            if source_type == "table":
                chunk = _make_chunk(text, page, chapter, section, source_type)
                chunks.append(chunk)
                parent_store[chunk["chunk_id"]] = text
                continue

            parent_texts = parent_splitter.split_text(text)
            for parent_text in parent_texts:
                pid = str(uuid.uuid4())
                parent_store[pid] = parent_text

                child_texts = child_splitter.split_text(parent_text)
                if not child_texts:
                    # Parent itself is small enough to be a single child
                    chunk = _make_chunk(
                        parent_text, page, chapter, section, source_type, pid,
                    )
                    chunks.append(chunk)
                    continue

                for child_text in child_texts:
                    chunk = _make_chunk(
                        child_text, page, chapter, section, source_type, pid,
                    )
                    chunks.append(chunk)

        logger.info("ParentChildChunker: produced %d child chunks, %d parents",
                     len(chunks), len(parent_store))
        return chunks, parent_store
