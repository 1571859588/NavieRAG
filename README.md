# NavieRAG

A clean and minimal implementation of **Naive RAG** (Retrieval-Augmented Generation) based on the seminal paper:

> Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, arXiv:2005.11401, 2020.

This repository is used as a **baseline** in the [EDA-knowledge-evolution](https://github.com/1571859588/EDA-knowledge-evolution) project to benchmark against multi-agent memory-based approaches in the EDA domain.

## Architecture

```
Documents → Chunker → Embedder → FAISS Index
                                      ↑
Query → Embedder → Retriever (Top-K) → Context → LLM → Answer
```

## Features

- Document ingestion & chunking
- Embedding with `sentence-transformers`
- FAISS-based vector retrieval
- Any OpenAI-compatible LLM API for generation
- Simple CLI evaluation script with BLEU / ROUGE-L / BERTScore metrics

## Project Structure

```
NavieRAG/
├── naive_rag/
│   ├── __init__.py
│   ├── chunker.py          # Document loading & chunking
│   ├── embedder.py         # Embedding model wrapper
│   ├── retriever.py        # FAISS retrieval
│   └── generator.py        # LLM generation (OpenAI-compatible)
├── pipeline.py             # End-to-end RAG pipeline
├── evaluate.py             # Evaluation script (BLEU/ROUGE/BERTScore)
├── ingest.py               # Build the FAISS index from docs
├── config.yaml             # Configuration file
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Install dependencies
uv pip install -r requirements.txt

# Step 1: Ingest documents and build index
python ingest.py --docs_dir ./docs --index_dir ./index

# Step 2: Query the pipeline
python pipeline.py --query "How do I run global placement in OpenROAD?"

# Step 3: Run evaluation on ORD-QA
python evaluate.py \
  --dataset ../benchmarks/ORD-QA/datasets \
  --index_dir ./index \
  --top_k 5 \
  --output results.json
```

## Configuration

Edit `config.yaml` to set LLM API endpoint, embedding model, chunk size, etc.
