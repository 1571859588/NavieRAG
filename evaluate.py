"""
evaluate.py – Evaluate Naive RAG on the ORD-QA benchmark.

Metrics computed: BLEU-1/2/3/4, ROUGE-L, BERTScore (F1).

Usage:
    python evaluate.py \
        --dataset ../benchmarks/ORD-QA/datasets \
        --index_dir ./index \
        --config config.yaml \
        --top_k 5 \
        --output results.json
"""

import argparse
import json
import os
from pathlib import Path

import yaml
from tqdm import tqdm

from naive_rag.embedder import Embedder
from naive_rag.retriever import FAISSRetriever
from naive_rag.generator import LLMGenerator
from pipeline import run_query, build_prompt

# ── Metric helpers ─────────────────────────────────────────────────────────────
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import bert_score as bs_module

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
_smoother = SmoothingFunction().method1
_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def bleu(reference: str, hypothesis: str) -> dict:
    ref_tokens = nltk.word_tokenize(reference.lower())
    hyp_tokens = nltk.word_tokenize(hypothesis.lower())
    return {
        f"bleu-{n}": sentence_bleu(
            [ref_tokens], hyp_tokens,
            weights=tuple([1 / n] * n + [0] * (4 - n)),
            smoothing_function=_smoother,
        )
        for n in range(1, 5)
    }


def rouge_l(reference: str, hypothesis: str) -> float:
    return _rouge.score(reference, hypothesis)["rougeL"].fmeasure


def bert_score(references: list, hypotheses: list) -> list:
    P, R, F = bs_module.score(hypotheses, references, lang="en", verbose=False)
    return F.tolist()


# ── Dataset loader ─────────────────────────────────────────────────────────────

def load_ord_qa(dataset_dir: str) -> list:
    """Load ORD-QA samples. Expects JSON files or a JSONL in dataset_dir."""
    samples = []
    for p in sorted(Path(dataset_dir).rglob("*.json*")):
        with open(p, encoding="utf-8") as f:
            if p.suffix == ".jsonl":
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
            else:
                data = json.load(f)
                if isinstance(data, list):
                    samples.extend(data)
                else:
                    samples.append(data)
    return samples


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate Naive RAG on ORD-QA.")
    parser.add_argument("--dataset",   required=True,          help="Path to ORD-QA dataset directory.")
    parser.add_argument("--index_dir", default="./index",      help="Path to FAISS index directory.")
    parser.add_argument("--config",    default="config.yaml",  help="Path to config.yaml.")
    parser.add_argument("--top_k",     type=int, default=None, help="Override retrieval top_k.")
    parser.add_argument("--output",    default="results.json", help="Output file for detailed results.")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    top_k = args.top_k or cfg["retrieval"]["top_k"]

    embedder  = Embedder(cfg["embedding"]["model_name"], cfg["embedding"]["device"])
    retriever = FAISSRetriever.load(args.index_dir)
    generator = LLMGenerator(
        api_base=cfg["llm"]["api_base"],
        api_key=cfg["llm"]["api_key"],
        model=cfg["llm"]["model"],
        temperature=cfg["llm"]["temperature"],
        max_tokens=cfg["llm"]["max_tokens"],
    )

    samples = load_ord_qa(args.dataset)
    print(f"[evaluate] Loaded {len(samples)} samples from '{args.dataset}'.")

    predictions, references, detailed = [], [], []
    for sample in tqdm(samples, desc="Evaluating"):
        question = sample.get("question", sample.get("query", ""))
        gold_answer = sample.get("answer", sample.get("reference", ""))

        result = run_query(
            query=question,
            retriever=retriever,
            embedder=embedder,
            generator=generator,
            prompt_template=cfg["prompt_template"],
            top_k=top_k,
        )

        predictions.append(result["answer"])
        references.append(gold_answer)

        b = bleu(gold_answer, result["answer"])
        r = rouge_l(gold_answer, result["answer"])
        detailed.append({
            "question": question,
            "gold": gold_answer,
            "pred": result["answer"],
            **b,
            "rouge_l": r,
        })

    # BERTScore (batched over all samples)
    bert_f1_list = bert_score(references, predictions)
    for item, bf in zip(detailed, bert_f1_list):
        item["bert_score_f1"] = bf

    # Aggregate
    n = len(detailed)
    agg = {
        metric: round(sum(d[metric] for d in detailed) / n, 4)
        for metric in ["bleu-1", "bleu-2", "bleu-3", "bleu-4", "rouge_l", "bert_score_f1"]
    }

    print("\n" + "=" * 50)
    print("Evaluation Results (Naive RAG on ORD-QA)")
    print("=" * 50)
    for k, v in agg.items():
        print(f"  {k:<20}: {v:.4f}")

    output = {"aggregate": agg, "details": detailed}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n[evaluate] Full results saved to '{args.output}'.")


if __name__ == "__main__":
    main()
