"""
retriever.py – FAISS-based dense retriever.

Supports:
  - Building a flat inner-product (cosine) index from chunk embeddings.
  - Saving / loading the index and metadata to disk.
  - Retrieving top-K chunks for a query embedding.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np


class FAISSRetriever:
    """Builds and queries a FAISS flat index for nearest-neighbour retrieval."""

    INDEX_FILE = "faiss.index"
    META_FILE = "metadata.jsonl"

    def __init__(self, dim: int):
        self.dim = dim
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dim)
        self.metadata: List[dict] = []   # parallel list to the FAISS vectors

    # ─── Build ─────────────────────────────────────────────────────────────────

    def add(self, embeddings: np.ndarray, chunks: List[dict]) -> None:
        """Add pre-computed embeddings and their corresponding chunk metadata."""
        assert embeddings.shape[0] == len(chunks), (
            "Number of embeddings must match number of chunks."
        )
        self.index.add(embeddings)
        self.metadata.extend(chunks)

    # ─── Persist ───────────────────────────────────────────────────────────────

    def save(self, index_dir: str) -> None:
        Path(index_dir).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(Path(index_dir) / self.INDEX_FILE))
        with open(Path(index_dir) / self.META_FILE, "w", encoding="utf-8") as f:
            for item in self.metadata:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[FAISSRetriever] Saved {self.index.ntotal} vectors to '{index_dir}'.")

    @classmethod
    def load(cls, index_dir: str) -> "FAISSRetriever":
        index_path = Path(index_dir) / cls.INDEX_FILE
        meta_path = Path(index_dir) / cls.META_FILE
        if not index_path.exists():
            raise FileNotFoundError(f"No FAISS index found at '{index_path}'. Run ingest.py first.")
        loaded_index = faiss.read_index(str(index_path))
        retriever = cls(dim=loaded_index.d)
        retriever.index = loaded_index
        with open(meta_path, "r", encoding="utf-8") as f:
            retriever.metadata = [json.loads(line) for line in f if line.strip()]
        print(f"[FAISSRetriever] Loaded {retriever.index.ntotal} vectors from '{index_dir}'.")
        return retriever

    # ─── Query ─────────────────────────────────────────────────────────────────

    def retrieve(self, query_embedding: np.ndarray,
                 top_k: int = 5) -> List[Tuple[dict, float]]:
        """Return a list of (chunk_dict, score) sorted by descending similarity."""
        q = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(q, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.metadata[idx], float(score)))
        return results
