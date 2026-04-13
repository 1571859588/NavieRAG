"""
ingest_ordqa.py  –  将 ORD-QA 文档库写入 FAISS 向量索引（NavieRAG）。

ORD-QA 使用的文档库是 openroad_documentation.json，其中每个条目是一个
已预切好的 OpenROAD 文档 chunk（带有唯一的 chunk id），这里直接读入并做二次
字符级切片（如内容过长），然后用 sentence-transformers 编码后存入 FAISS。

使用方法（在 baselines/naive_rag 根目录）：
    uv run python eda_eval/ingest_ordqa.py \\
        --doc_json  ../../benchmarks/ORD-QA/benchmark/openroad_documentation.json \\
        --index_dir eda_eval/index \\
        --config    eda_eval/config_ordqa.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

# 把项目根目录加入 sys.path，使 naive_rag 包可以被直接导入
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from naive_rag.embedder import Embedder
from naive_rag.retriever import FAISSRetriever

load_dotenv()


# ── 配置加载（支持 ${VAR:default} 展开） ───────────────────────────────────────

def _expand_env(val: str) -> str:
    def replacer(m: re.Match) -> str:
        parts = m.group(1).split(":", 1)
        return os.environ.get(parts[0], parts[1] if len(parts) > 1 else "")
    return re.sub(r"\$\{([^}]+)\}", replacer, val) if isinstance(val, str) else val


def deep_expand(obj):
    if isinstance(obj, dict):
        return {k: deep_expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_expand(i) for i in obj]
    return _expand_env(obj) if isinstance(obj, str) else obj


def load_config(config_path: str) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return deep_expand(yaml.safe_load(f))


# ── 文档加载（支持 JSON 列表 / dict 两种格式） ────────────────────────────────

def load_documentation(doc_json: str) -> list[dict]:
    """载入 openroad_documentation.json，返回统一格式的 chunk 列表。

    每个 chunk 格式：{"id": str, "content": str}
    """
    with open(doc_json, encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        # 标准列表格式
        chunks = []
        for item in raw:
            content = item.get("content") or item.get("text") or item.get("body", "")
            chunks.append({"id": str(item.get("id", "")), "content": content})
        return chunks
    if isinstance(raw, dict):
        # key→value 字典格式（key 即 chunk id，value 即文本）
        return [{"id": k, "content": v} for k, v in raw.items()]
    msg = f"Unrecognized format in {doc_json}"
    raise ValueError(msg)


# ── 字符级切片（如内容超过配置的 chunk_size） ─────────────────────────────────

def maybe_split_chunk(chunk: dict, chunk_size: int, overlap: int) -> list[dict]:
    """若 chunk 内容超过 chunk_size（字符数），进行二次切片；否则直接返回。"""
    text = chunk["content"]
    if len(text) <= chunk_size:
        return [chunk]

    sub_chunks = []
    start = 0
    sub_idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        sub_chunks.append({
            "id": f"{chunk['id']}__sub{sub_idx}",
            "content": text[start:end],
        })
        sub_idx += 1
        start += chunk_size - overlap
    return sub_chunks


# ── 主入口 ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="将 ORD-QA 文档库写入 FAISS 索引（NavieRAG）。"
    )
    parser.add_argument(
        "--doc_json",
        required=True,
        help="openroad_documentation.json 路径",
    )
    parser.add_argument(
        "--index_dir",
        default="eda_eval/index",
        help="FAISS 索引输出目录",
    )
    parser.add_argument(
        "--config",
        default="eda_eval/config_ordqa.yaml",
        help="EDA 评估配置文件路径",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    chunk_size = cfg["chunking"]["chunk_size"]
    chunk_overlap = cfg["chunking"]["chunk_overlap"]

    # 1. 加载文档
    print(f"[ingest] 读取文档：{args.doc_json}")
    raw_chunks = load_documentation(args.doc_json)
    print(f"[ingest] 原始 chunk 数：{len(raw_chunks)}")

    # 2. 二次切片（如有超长 chunk）
    all_chunks = []
    for c in raw_chunks:
        all_chunks.extend(maybe_split_chunk(c, chunk_size, chunk_overlap))
    print(f"[ingest] 切片后 chunk 总数：{len(all_chunks)}")

    # 3. 构造用于 FAISSRetriever 的 metadata dict（保留 chunk id 供命中率计算）
    meta_list = [
        {"text": c["content"], "source": c["id"], "chunk_id": i}
        for i, c in enumerate(all_chunks)
    ]

    # 4. Embedding
    emb_cfg = cfg["embedding"]
    embedder = Embedder(model_name=emb_cfg["model_name"], device=emb_cfg["device"])
    texts = [m["text"] for m in meta_list]
    print("[ingest] 正在编码文档向量…")
    embeddings = embedder.encode(texts)

    # 5. 建立 FAISS 索引并保存
    retriever = FAISSRetriever(dim=embedder.dim)
    retriever.add(embeddings, meta_list)
    retriever.save(args.index_dir)
    print(f"[ingest] ✅ 索引完成，已保存至 '{args.index_dir}'。")


if __name__ == "__main__":
    main()
