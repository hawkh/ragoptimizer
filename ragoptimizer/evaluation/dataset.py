from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger("ragoptimizer.evaluation.dataset")


@dataclass
class QAPair:
    """A single question-answer pair with optional location metadata."""

    question: str
    answer: str
    page: Optional[int] = None
    section: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class QADataset:
    """Dataset of question-answer pairs for RAG evaluation.

    Supports loading from JSONL files, splitting into train/val sets,
    and serialization back to JSONL format.
    """

    pairs: List[QAPair]
    name: str = "unnamed"

    @classmethod
    def from_jsonl(cls, path: str, name: Optional[str] = None) -> QADataset:
        """Load from a JSONL file.

        Each line must be a JSON object with at least ``question`` and ``answer`` keys.
        Optional keys: ``page``, ``section``, plus any extra metadata.
        """
        pairs: List[QAPair] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning("Skipping malformed JSON at line %d in %s: %s", line_num, path, e)
                    continue
                if "question" not in obj or "answer" not in obj:
                    logger.warning("Skipping line %d in %s: missing 'question' or 'answer'", line_num, path)
                    continue
                pairs.append(
                    QAPair(
                        question=obj["question"],
                        answer=obj["answer"],
                        page=obj.get("page"),
                        section=obj.get("section"),
                        metadata={
                            k: v
                            for k, v in obj.items()
                            if k not in ("question", "answer", "page", "section")
                        },
                    )
                )
        logger.info("Loaded %d QA pairs from %s", len(pairs), path)
        return cls(pairs=pairs, name=name or path)

    @classmethod
    def from_list(cls, items: List[Dict], name: str = "inline") -> QADataset:
        """Create from a list of dicts, each with ``question`` and ``answer`` keys."""
        pairs = [
            QAPair(
                question=d["question"],
                answer=d["answer"],
                page=d.get("page"),
                section=d.get("section"),
                metadata={k: v for k, v in d.items() if k not in ("question", "answer", "page", "section")},
            )
            for d in items
        ]
        return cls(pairs=pairs, name=name)

    def split(self, val_ratio: float = 0.2, seed: int = 42) -> Tuple[QADataset, QADataset]:
        """Split into train/val datasets.

        Args:
            val_ratio: Fraction of data to use for validation (0.0 to 1.0).
            seed: Random seed for reproducibility.

        Returns:
            Tuple of (train_dataset, val_dataset).
        """
        val_ratio = max(0.01, min(0.99, val_ratio))
        if not 0.0 < val_ratio < 1.0:
            raise ValueError(f"val_ratio must be between 0 and 1 exclusive, got {val_ratio}")

        if len(self.pairs) < 2:
            raise ValueError("Dataset too small to split (need at least 2 pairs)")

        rng = random.Random(seed)
        indices = list(range(len(self.pairs)))
        rng.shuffle(indices)
        n_val = max(1, int(len(indices) * val_ratio))
        val_idx = set(indices[:n_val])
        train = [self.pairs[i] for i in range(len(self.pairs)) if i not in val_idx]
        val = [self.pairs[i] for i in range(len(self.pairs)) if i in val_idx]
        return (
            QADataset(pairs=train, name=f"{self.name}_train"),
            QADataset(pairs=val, name=f"{self.name}_val"),
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> QAPair:
        return self.pairs[idx]

    def __iter__(self) -> Iterator[QAPair]:
        return iter(self.pairs)

    def to_jsonl(self, path: str) -> None:
        """Save to a JSONL file."""
        with open(path, "w", encoding="utf-8") as f:
            for p in self.pairs:
                obj: Dict = {"question": p.question, "answer": p.answer}
                if p.page is not None:
                    obj["page"] = p.page
                if p.section:
                    obj["section"] = p.section
                obj.update(p.metadata)
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        logger.info("Saved %d QA pairs to %s", len(self.pairs), path)

    def summary(self) -> str:
        """Return a human-readable summary of the dataset."""
        n = len(self.pairs)
        with_page = sum(1 for p in self.pairs if p.page is not None)
        with_section = sum(1 for p in self.pairs if p.section)
        avg_q_len = sum(len(p.question.split()) for p in self.pairs) / max(n, 1)
        avg_a_len = sum(len(p.answer.split()) for p in self.pairs) / max(n, 1)
        return (
            f"QADataset('{self.name}'): {n} pairs | "
            f"with_page: {with_page} | with_section: {with_section} | "
            f"avg_q_words: {avg_q_len:.1f} | avg_a_words: {avg_a_len:.1f}"
        )
