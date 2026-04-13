"""
evaluate_ordqa.py  –  NavieRAG × ORD-QA 完整评估脚本。

评估指标（与 ORD-QA 原论文对齐，与 GraphRAG baseline 脚本完全可比）：
  - BLEU-1/2/3/4      N-gram 精确匹配
  - ROUGE-L           最长公共子序列 F1
  - BERTScore F1      语义相似度（DeBERTa-xlarge-mnli）
  - Recall@K          检索文档 ID 命中率
                      （Gold reference chunk id 是否出现在 Top-K 中）

使用方法（在 baselines/naive_rag 根目录）：
    uv run python eda_eval/evaluate_ordqa.py \\
        --benchmark  ../../benchmarks/ORD-QA/benchmark/ORD-QA.jsonl \\
        --index_dir  eda_eval/index \\
        --config     eda_eval/config_ordqa.yaml \\
        --output     eda_eval/results_naiverag.json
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
from tqdm import tqdm

# 把项目根加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from naive_rag.embedder import Embedder
from naive_rag.generator import LLMGenerator
from naive_rag.retriever import FAISSRetriever

load_dotenv()

# ── 指标计算 ──────────────────────────────────────────────────────────────────
import nltk
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

_smoother = SmoothingFunction().method1
_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def compute_bleu(reference: str, hypothesis: str) -> dict[str, float]:
    ref_tok = nltk.word_tokenize(reference.lower())
    hyp_tok = nltk.word_tokenize(hypothesis.lower())
    return {
        f"bleu-{n}": sentence_bleu(
            [ref_tok],
            hyp_tok,
            weights=tuple([1 / n] * n + [0] * (4 - n)),
            smoothing_function=_smoother,
        )
        for n in range(1, 5)
    }


def compute_rouge_l(reference: str, hypothesis: str) -> float:
    return _rouge.score(reference, hypothesis)["rougeL"].fmeasure


def compute_bert_score(references: list[str], hypotheses: list[str]) -> list[float]:
    import bert_score as bs
    _, _, F = bs.score(hypotheses, references, lang="en", verbose=False)  # noqa: N806
    return F.tolist()


def compute_recall_at_k(
    retrieved_sources: list[str],
    gold_refs: list[str],
) -> float:
    """计算检索命中率。

    ORD-QA 的 'reference' 字段是 chunk id 列表（如 ['global_routing_12']）。
    检索器返回的 metadata['source'] 字段存储的正是 chunk id（由 ingest_ordqa.py 写入）。
    只要 gold_refs 中至少有一个 id 出现在 retrieved_sources 中，即视为命中。
    """
    if not gold_refs:
        return 0.0
    retrieved_set = set(retrieved_sources)
    hits = sum(1 for ref in gold_refs if ref in retrieved_set)
    return hits / len(gold_refs)


# ── 配置加载 ──────────────────────────────────────────────────────────────────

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


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return deep_expand(yaml.safe_load(f))


# ── 数据加载 ──────────────────────────────────────────────────────────────────

def load_benchmark(benchmark_path: str) -> list[dict]:
    samples = []
    with open(benchmark_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def filter_samples(
    samples: list[dict],
    question_types: list[str] | None,
    max_samples: int,
) -> list[dict]:
    if question_types:
        type_set = {t.strip().lower() for t in question_types}
        samples = [s for s in samples if s.get("type", "").lower() in type_set]
    if max_samples > 0:
        samples = samples[:max_samples]
    return samples


# ── Pipeline 单步查询 ─────────────────────────────────────────────────────────

def run_one(
    question: str,
    retriever: FAISSRetriever,
    embedder: Embedder,
    generator: LLMGenerator,
    prompt_template: str,
    top_k: int,
) -> tuple[str, list[str]]:
    """执行单次 RAG 查询，返回 (gen_answer, retrieved_chunk_ids)。"""
    q_emb = embedder.encode([question], show_progress=False)[0]
    results = retriever.retrieve(q_emb, top_k=top_k)

    # 拼接 context（显示来源 chunk id，便于后续分析）
    context_parts = []
    for meta, score in results:
        src = meta.get("source", "unknown")
        context_parts.append(f"[来源: {src}]\n{meta['text']}")
    context = "\n\n---\n\n".join(context_parts)

    prompt = prompt_template.format(context=context, question=question)
    answer = generator.generate(prompt)

    retrieved_ids = [meta.get("source", "") for meta, _ in results]
    return answer, retrieved_ids


# ── 主评估循环 ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="NavieRAG × ORD-QA 评估脚本")
    parser.add_argument("--benchmark",      required=True,                     help="ORD-QA.jsonl 文件路径")
    parser.add_argument("--index_dir",      default="eda_eval/index",          help="FAISS 索引目录")
    parser.add_argument("--config",         default="eda_eval/config_ordqa.yaml", help="EDA 配置文件路径")
    parser.add_argument("--output",         default="eda_eval/results_naiverag.json", help="结果 JSON 输出路径")
    parser.add_argument("--top_k",          type=int, default=None,            help="覆盖配置中的 top_k")
    parser.add_argument("--question_types", default=None,                      help="只评估指定类型（逗号分隔）")
    parser.add_argument("--max_samples",    type=int, default=-1,              help="最大样本数（调试用）")
    args = parser.parse_args()

    # 加载配置
    cfg = load_config(args.config)
    top_k = args.top_k or cfg["retrieval"]["top_k"]

    # 组件初始化
    print(f"[evaluate] 加载 FAISS 索引：{args.index_dir}")
    embedder = Embedder(
        model_name=cfg["embedding"]["model_name"],
        device=cfg["embedding"]["device"],
    )
    retriever = FAISSRetriever.load(args.index_dir)
    generator = LLMGenerator(
        api_base=cfg["llm"]["api_base"],
        api_key=cfg["llm"]["api_key"],
        model=cfg["llm"]["model"],
        temperature=float(cfg["llm"]["temperature"]),
        max_tokens=int(cfg["llm"]["max_tokens"]),
    )
    prompt_template = cfg["prompt_template"]

    # 加载基准测试集
    print(f"[evaluate] 加载基准：{args.benchmark}")
    samples = load_benchmark(args.benchmark)

    question_types = args.question_types.split(",") if args.question_types else None
    samples = filter_samples(samples, question_types, args.max_samples)
    print(f"[evaluate] 共 {len(samples)} 条样本（类型过滤：{question_types}，top_k={top_k}）")

    # 主循环
    detailed: list[dict] = []
    predictions: list[str] = []
    references: list[str] = []

    for sample in tqdm(samples, desc="NavieRAG 查询中"):
        question  = sample.get("question", "").strip()
        gold_ans  = sample.get("answer", "").strip()
        gold_refs = sample.get("reference", [])  # ORD-QA chunk id 列表

        try:
            pred_ans, pred_ids = run_one(
                question, retriever, embedder, generator, prompt_template, top_k
            )
        except Exception as e:  # noqa: BLE001
            print(f"\n  [警告] 样本 id={sample.get('id')} 失败：{e}")
            pred_ans, pred_ids = "", []

        bleu_scores = compute_bleu(gold_ans, pred_ans)
        rl = compute_rouge_l(gold_ans, pred_ans)
        recall = compute_recall_at_k(pred_ids, gold_refs)

        record = {
            "id":             sample.get("id"),
            "type":           sample.get("type"),
            "question":       question,
            "gold":           gold_ans,
            "pred":           pred_ans,
            "gold_refs":      gold_refs,
            "pred_chunk_ids": pred_ids,
            "recall@k":       recall,
            "rouge_l":        rl,
            **bleu_scores,
        }
        detailed.append(record)
        predictions.append(pred_ans)
        references.append(gold_ans)

    # BERTScore（批量）
    print("[evaluate] 计算 BERTScore（批量）…")
    bert_f1 = compute_bert_score(references, predictions)
    for item, bf in zip(detailed, bert_f1):
        item["bert_score_f1"] = bf

    # 汇总
    n = len(detailed)
    scalar_keys = ["bleu-1", "bleu-2", "bleu-3", "bleu-4", "rouge_l", "recall@k", "bert_score_f1"]
    aggregate = {
        k: round(sum(d.get(k, 0.0) for d in detailed) / n, 4)
        for k in scalar_keys
    }

    # 按问题类型分层
    by_type: dict[str, dict] = {}
    for qtype in {"functionality", "vlsi_flow", "gui & installation & test"}:
        subset = [d for d in detailed if d.get("type", "") == qtype]
        if subset:
            by_type[qtype] = {
                k: round(sum(d.get(k, 0.0) for d in subset) / len(subset), 4)
                for k in scalar_keys
            }
            by_type[qtype]["count"] = len(subset)

    # 打印汇总
    print("\n" + "=" * 60)
    print("  NavieRAG × ORD-QA 评估结果")
    print("=" * 60)
    print(f"  样本总数 : {n}   |   top_k : {top_k}")
    print(f"  {'指标':<22} {'值':>8}")
    print("  " + "-" * 32)
    for k, v in aggregate.items():
        print(f"  {k:<22} {v:>8.4f}")
    if by_type:
        print()
        print("  按问题类型细分：")
        for qtype, metrics in by_type.items():
            cnt = metrics.pop("count")
            print(f"    [{qtype}]  n={cnt}")
            for mk, mv in metrics.items():
                print(f"      {mk:<20} {mv:.4f}")
            metrics["count"] = cnt
    print("=" * 60)

    # 写出 JSON
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "config": {
            "model":           cfg["llm"]["model"],
            "embedding_model": cfg["embedding"]["model_name"],
            "top_k":           top_k,
            "benchmark":       args.benchmark,
            "total_samples":   n,
            "question_types":  question_types,
        },
        "aggregate": aggregate,
        "by_type":   by_type,
        "details":   detailed,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[evaluate] 完整结果已写入：{output_path}")


if __name__ == "__main__":
    main()
