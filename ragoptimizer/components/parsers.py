from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

from .base import BaseComponent

logger = logging.getLogger("ragoptimizer")


class DoclingParser(BaseComponent):
    """Parse PDFs using the *docling* document-understanding library.

    Docling provides layout-aware parsing that classifies content into
    semantic labels (TITLE, SECTION_HEADER, TABLE, TEXT, etc.).  This
    parser maps those labels into a normalised element schema consumed
    by downstream chunkers.
    """

    # ------------------------------------------------------------------
    # BaseComponent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "DoclingParser"

    def get_params(self) -> Dict[str, Any]:
        return {}

    def set_params(self, **params: Any) -> None:
        pass

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def __call__(self, pdf_paths: List[str]) -> List[Dict]:
        """Parse one or more PDFs and return a flat list of elements.

        Parameters
        ----------
        pdf_paths:
            Filesystem paths to PDF files.

        Returns
        -------
        list[dict]
            Each dict has keys: ``page``, ``chapter``, ``section``,
            ``text``, ``type`` (``"text"`` or ``"table"``), ``source_file``.
        """
        try:
            from docling.document_converter import DocumentConverter  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "docling is required for DoclingParser. "
                "Install it with: pip install docling"
            )

        converter = DocumentConverter()
        elements: List[Dict] = []

        for pdf_path in pdf_paths:
            source_file = os.path.basename(pdf_path)

            if not os.path.exists(pdf_path):
                logger.warning("DoclingParser: file not found, skipping: %s", pdf_path)
                continue

            logger.info("DoclingParser: processing %s", source_file)

            try:
                result = converter.convert(pdf_path)
            except Exception as e:
                logger.error("docling failed on %s: %s", pdf_path, e)
                continue
            doc = result.document

            current_chapter = ""
            current_section = ""

            for item in doc.iterate_items():
                # docling returns (item, level) tuples or plain items
                if isinstance(item, tuple):
                    item = item[0]

                label = getattr(item, "label", "TEXT")
                label_str = str(label).upper()
                page_no = self._extract_page(item)
                raw_text = self._extract_text(item)

                if not raw_text and label_str != "TABLE":
                    continue

                if label_str == "TITLE":
                    current_chapter = raw_text
                    continue

                if label_str in ("SECTION_HEADER", "SECTION-HEADER"):
                    current_section = raw_text
                    continue

                if label_str == "TABLE":
                    table_md = self._export_table_md(item) or raw_text
                    elements.append({
                        "page": page_no,
                        "chapter": current_chapter,
                        "section": current_section,
                        "text": table_md,
                        "type": "table",
                        "source_file": source_file,
                    })
                    continue

                # TEXT, LIST_ITEM, CAPTION, and any other label
                elements.append({
                    "page": page_no,
                    "chapter": current_chapter,
                    "section": current_section,
                    "text": raw_text,
                    "type": "text",
                    "source_file": source_file,
                })

        if not elements:
            raise RuntimeError("No documents were successfully parsed")

        logger.info("DoclingParser: extracted %d elements from %d files",
                     len(elements), len(pdf_paths))
        return elements

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_page(item: Any) -> int:
        """Best-effort page number extraction from a docling item."""
        # docling >=2 stores provenance in item.prov list
        prov = getattr(item, "prov", None)
        if prov and len(prov) > 0:
            first = prov[0]
            page = getattr(first, "page_no", getattr(first, "page", 0))
            return int(page) if page else 0
        return 0

    @staticmethod
    def _extract_text(item: Any) -> str:
        """Extract plain text from a docling item."""
        if hasattr(item, "text"):
            return str(item.text).strip()
        if hasattr(item, "export_to_markdown"):
            return str(item.export_to_markdown()).strip()
        return ""

    @staticmethod
    def _export_table_md(item: Any) -> str:
        """Export a TABLE item to Markdown."""
        if hasattr(item, "export_to_markdown"):
            return str(item.export_to_markdown()).strip()
        return ""


class PDFPlumberParser(BaseComponent):
    """Parse PDFs using *pdfplumber* (tables) and *PyMuPDF* (headings).

    Text spans whose bounding boxes overlap with detected table regions
    are filtered out to avoid duplication.  Font-size heuristics from
    PyMuPDF identify chapter headings (>=14 pt) and section headings
    (>=12 pt).
    """

    # ------------------------------------------------------------------
    # BaseComponent interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "PDFPlumberParser"

    def get_params(self) -> Dict[str, Any]:
        return {}

    def set_params(self, **params: Any) -> None:
        pass

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def __call__(self, pdf_paths: List[str]) -> List[Dict]:
        """Parse one or more PDFs and return a flat list of elements.

        Parameters
        ----------
        pdf_paths:
            Filesystem paths to PDF files.

        Returns
        -------
        list[dict]
            Each dict has keys: ``page``, ``chapter``, ``section``,
            ``text``, ``type`` (``"text"`` or ``"table"``), ``source_file``.
        """
        try:
            import pdfplumber  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "pdfplumber is required for PDFPlumberParser. "
                "Install it with: pip install pdfplumber"
            )
        try:
            import fitz  # type: ignore[import-untyped]  # PyMuPDF
        except ImportError:
            raise ImportError(
                "PyMuPDF is required for PDFPlumberParser. "
                "Install it with: pip install pymupdf"
            )

        elements: List[Dict] = []

        for pdf_path in pdf_paths:
            source_file = os.path.basename(pdf_path)

            if not os.path.exists(pdf_path):
                logger.warning("PDFPlumberParser: file not found, skipping: %s", pdf_path)
                continue

            logger.info("PDFPlumberParser: processing %s", source_file)

            # --- Phase 1: heading detection via PyMuPDF (font sizes) ---
            heading_map: Dict[int, List[Dict[str, str]]] = {}
            try:
                fitz_doc = fitz.open(pdf_path)
                for page_idx in range(len(fitz_doc)):
                    fitz_page = fitz_doc[page_idx]
                    page_no = page_idx + 1
                    blocks = fitz_page.get_text("dict", flags=0)["blocks"]
                    headings: List[Dict[str, str]] = []
                    for block in blocks:
                        for line in block.get("lines", []):
                            for span in line.get("spans", []):
                                size = span.get("size", 0)
                                text = span.get("text", "").strip()
                                if not text:
                                    continue
                                if size >= 14:
                                    headings.append({"level": "chapter", "text": text})
                                elif size >= 12:
                                    headings.append({"level": "section", "text": text})
                    heading_map[page_no] = headings
                fitz_doc.close()
            except Exception as e:
                logger.warning(
                    "PDFPlumberParser: PyMuPDF heading detection failed for %s: %s "
                    "— heading detection degrades to 'Unknown' but parsing continues",
                    pdf_path, e,
                )

            # --- Phase 2: table + text extraction via pdfplumber ---
            current_chapter = ""
            current_section = ""

            pdf = pdfplumber.open(pdf_path)
            for page_idx, page in enumerate(pdf.pages):
                page_no = page_idx + 1

                # Update heading context from PyMuPDF data
                for h in heading_map.get(page_no, []):
                    if h["level"] == "chapter":
                        current_chapter = h["text"]
                    else:
                        current_section = h["text"]

                # Collect table bounding boxes for text-filtering
                table_bboxes = []
                tables = page.find_tables()
                for table in tables:
                    table_bboxes.append(table.bbox)
                    extracted = table.extract()
                    md = self._table_to_markdown(extracted)
                    if md.strip():
                        elements.append({
                            "page": page_no,
                            "chapter": current_chapter,
                            "section": current_section,
                            "text": md,
                            "type": "table",
                            "source_file": source_file,
                        })

                # Extract words, filter those overlapping with tables
                words = page.extract_words()
                filtered_words = [
                    w for w in words
                    if not self._word_in_any_bbox(w, table_bboxes)
                ]

                if filtered_words:
                    # Re-assemble running text from filtered words
                    prose = " ".join(w["text"] for w in filtered_words)
                    prose = prose.strip()
                    if prose:
                        elements.append({
                            "page": page_no,
                            "chapter": current_chapter,
                            "section": current_section,
                            "text": prose,
                            "type": "text",
                            "source_file": source_file,
                        })
            pdf.close()

        if not elements:
            raise RuntimeError("No documents were successfully parsed")

        logger.info("PDFPlumberParser: extracted %d elements from %d files",
                     len(elements), len(pdf_paths))
        return elements

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _word_in_any_bbox(
        word: Dict[str, Any],
        bboxes: List[tuple],
    ) -> bool:
        """Return True if the word's centre falls within any bbox."""
        wx = (word["x0"] + word["x1"]) / 2
        wy = (word["top"] + word["bottom"]) / 2
        for x0, top, x1, bottom in bboxes:
            if x0 <= wx <= x1 and top <= wy <= bottom:
                return True
        return False

    @staticmethod
    def _table_to_markdown(rows: List[List]) -> str:
        """Convert a list-of-lists table to Markdown format."""
        if not rows:
            return ""
        cleaned: List[List[str]] = []
        for row in rows:
            cleaned.append([str(cell).strip() if cell else "" for cell in row])

        lines: List[str] = []
        header = cleaned[0]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join("---" for _ in header) + " |")
        for row in cleaned[1:]:
            # Pad or truncate to header length
            padded = row + [""] * (len(header) - len(row))
            lines.append("| " + " | ".join(padded[: len(header)]) + " |")
        return "\n".join(lines)
