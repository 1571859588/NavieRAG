"""
embedder.py – Wraps sentence-transformers to produce dense embeddings.
"""

from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """Wraps a SentenceTransformer model to encode texts into dense vectors."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str = "cpu"):
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: List[str], batch_size: int = 64,
               show_progress: bool = True) -> np.ndarray:
        """Encode a list of texts and return a float32 numpy array of shape (N, dim)."""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2-normalise for cosine similarity via dot
        )
        return embeddings.astype(np.float32)
