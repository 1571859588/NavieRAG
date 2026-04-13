"""
chunker.py – Load documents from a directory and split them into text chunks.

Supported formats: .txt, .md, .pdf
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import fitz  # PyMuPDF


class DocumentChunker:
    """Loads documents from a directory and splits them into overlapping chunks."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        """
        Args:
            chunk_size: Maximum number of characters per chunk.
            chunk_overlap: Number of overlapping characters between adjacent chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ─── Public API ────────────────────────────────────────────────────────────

    def load_and_chunk(self, docs_dir: str) -> List[dict]:
        """Recursively load all supported files and return a list of chunk dicts.

        Returns:
            List of dicts with keys ``text``, ``source``, ``chunk_id``.
        """
        docs_dir = Path(docs_dir)
        chunks = []
        for filepath in sorted(docs_dir.rglob("*")):
            if filepath.suffix.lower() in {".txt", ".md"}:
                text = filepath.read_text(encoding="utf-8", errors="ignore")
            elif filepath.suffix.lower() == ".pdf":
                text = self._read_pdf(filepath)
            else:
                continue
            chunks.extend(self._split_text(text, source=str(filepath)))
        return chunks

    # ─── Private Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _read_pdf(filepath: Path) -> str:
        doc = fitz.open(str(filepath))
        return "\n".join(page.get_text() for page in doc)

    def _split_text(self, text: str, source: str) -> List[dict]:
        chunks = []
        start = 0
        chunk_id = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {"text": chunk_text, "source": source, "chunk_id": chunk_id}
                )
                chunk_id += 1
            start += self.chunk_size - self.chunk_overlap
        return chunks
