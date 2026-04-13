"""
ingest.py – Build the FAISS index from a directory of documents.

Usage:
    python ingest.py --docs_dir ./docs --index_dir ./index [--config config.yaml]
"""

import argparse
import yaml

from naive_rag.chunker import DocumentChunker
from naive_rag.embedder import Embedder
from naive_rag.retriever import FAISSRetriever


def main():
    parser = argparse.ArgumentParser(description="Ingest documents and build FAISS index.")
    parser.add_argument("--docs_dir",   required=True,          help="Directory of source documents.")
    parser.add_argument("--index_dir",  default="./index",      help="Output directory for FAISS index.")
    parser.add_argument("--config",     default="config.yaml",  help="Path to config.yaml.")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # ── 1. Chunk documents ─────────────────────────────────────────────────────
    chunker = DocumentChunker(
        chunk_size=cfg["chunking"]["chunk_size"],
        chunk_overlap=cfg["chunking"]["chunk_overlap"],
    )
    print(f"[ingest] Loading documents from '{args.docs_dir}' …")
    chunks = chunker.load_and_chunk(args.docs_dir)
    print(f"[ingest] Created {len(chunks)} chunks.")

    # ── 2. Embed chunks ────────────────────────────────────────────────────────
    embedder = Embedder(
        model_name=cfg["embedding"]["model_name"],
        device=cfg["embedding"]["device"],
    )
    texts = [c["text"] for c in chunks]
    print("[ingest] Embedding chunks …")
    embeddings = embedder.encode(texts)

    # ── 3. Build & save FAISS index ────────────────────────────────────────────
    retriever = FAISSRetriever(dim=embedder.dim)
    retriever.add(embeddings, chunks)
    retriever.save(args.index_dir)
    print(f"[ingest] Done. Index saved to '{args.index_dir}'.")


if __name__ == "__main__":
    main()
