from __future__ import annotations

import logging
from typing import Any, Dict, List

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful tutor. Answer ONLY using the provided context.\n"
    "Always cite the page number and section name.\n"
    "If the answer is not in the context, say: "
    "'I could not find this information.'"
)

DEFAULT_USER_TEMPLATE = (
    "Context:\n\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer (cite sources):"
)


class PromptTemplate(BaseComponent):
    """Assemble retrieval context and a user question into LLM messages.

    Retrieved chunks are formatted with numbered source tags that include
    page number, section name, and content type.  The assembled context
    is truncated to ``max_context_chars`` by dropping trailing chunks
    (never mid-chunk) so the model always sees complete sources.
    """

    def __init__(
        self,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        user_template: str = DEFAULT_USER_TEMPLATE,
        max_context_chars: int = 12000,
    ) -> None:
        self.system_prompt = system_prompt
        self.user_template = user_template
        self.max_context_chars = max_context_chars

    # ------------------------------------------------------------------
    # BaseComponent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "PromptTemplate"

    def get_params(self) -> Dict[str, Any]:
        return {
            "system_prompt": self.system_prompt,
            "user_template": self.user_template,
            "max_context_chars": self.max_context_chars,
        }

    def set_params(self, **params: Any) -> None:
        if "system_prompt" in params:
            self.system_prompt = str(params["system_prompt"])
        if "user_template" in params:
            self.user_template = str(params["user_template"])
        if "max_context_chars" in params:
            self.max_context_chars = int(params["max_context_chars"])

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def __call__(self, question: str, chunks: List[Dict]) -> List[Dict]:
        """Build a message list for the LLM from a question and chunks.

        Parameters
        ----------
        question:
            The user's natural-language question.
        chunks:
            Retrieved (and optionally reranked) chunk dicts.  Each must
            have at least ``text``; ``page``, ``section``, and
            ``source_type`` are used for source tags when available.

        Returns
        -------
        list[dict]
            ``[{"role": "system", ...}, {"role": "user", ...}]``
        """
        context = self._build_context(chunks)
        user_content = self.user_template.format(
            context=context, question=question,
        )

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_context(self, chunks: List[Dict]) -> str:
        """Format chunks into a numbered context string.

        Chunks are added one at a time.  If including the next chunk
        would exceed ``max_context_chars``, it and all subsequent chunks
        are dropped (never truncated mid-chunk).
        """
        blocks: List[str] = []
        total_len = 0

        for idx, chunk in enumerate(chunks, start=1):
            page = chunk.get("page", "?")
            section = chunk.get("section", "") or chunk.get("chapter", "") or "N/A"
            source_type = (chunk.get("source_type", "text") or "text").upper()
            text = chunk.get("text", "")

            header = f"[Source {idx} | Page {page} | Section {section} | {source_type}]"
            block = f"{header}\n{text}"

            # Check whether adding this block would exceed the limit
            separator_len = 2 if blocks else 0  # "\n\n" between blocks
            if total_len + separator_len + len(block) > self.max_context_chars:
                logger.debug(
                    "PromptTemplate: truncating context at source %d/%d "
                    "(max_context_chars=%d)",
                    idx, len(chunks), self.max_context_chars,
                )
                break

            blocks.append(block)
            total_len += separator_len + len(block)

        return "\n\n".join(blocks)
