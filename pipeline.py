"""
pipeline.py – End-to-end Naive RAG query pipeline.

Usage:
    python pipeline.py --query "How do I run global placement in OpenROAD?" \
                       --index_dir ./index [--config config.yaml] [--top_k 5]
"""

import argparse
import yaml

from naive_rag.embedder import Embedder
from naive_rag.retriever import FAISSRetriever
from naive_rag.generator import LLMGenerator


def build_prompt(template: str, context: str, question: str) -> str:
    return template.format(context=context, question=question)


def run_query(query: str, retriever: FAISSRetriever, embedder: Embedder,
              generator: LLMGenerator, prompt_template: str, top_k: int = 5) -> dict:
    # 1. Embed query
    q_emb = embedder.encode([query], show_progress=False)[0]

    # 2. Retrieve top-K chunks
    results = retriever.retrieve(q_emb, top_k=top_k)
    context = "\n\n---\n\n".join(f"[Source: {r['source']}]\n{r['text']}" for r, _ in results)

    # 3. Build prompt & generate
    prompt = build_prompt(prompt_template, context=context, question=query)
    answer = generator.generate(prompt)

    return {
        "query": query,
        "retrieved_chunks": [{"text": r["text"], "source": r["source"], "score": s} for r, s in results],
        "answer": answer,
    }


def main():
    parser = argparse.ArgumentParser(description="Run a Naive RAG query.")
    parser.add_argument("--query",      required=True,          help="Question to answer.")
    parser.add_argument("--index_dir",  default="./index",      help="Path to FAISS index directory.")
    parser.add_argument("--config",     default="config.yaml",  help="Path to config.yaml.")
    parser.add_argument("--top_k",      type=int, default=None, help="Override top_k from config.")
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

    result = run_query(
        query=args.query,
        retriever=retriever,
        embedder=embedder,
        generator=generator,
        prompt_template=cfg["prompt_template"],
        top_k=top_k,
    )

    print("\n" + "=" * 60)
    print(f"Query: {result['query']}")
    print("=" * 60)
    print(f"\nAnswer:\n{result['answer']}")
    print("\nRetrieved sources:")
    for i, c in enumerate(result["retrieved_chunks"], 1):
        print(f"  [{i}] (score={c['score']:.4f}) {c['source']}")


if __name__ == "__main__":
    main()
