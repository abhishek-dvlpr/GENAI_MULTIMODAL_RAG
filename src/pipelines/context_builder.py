import sys

import yaml


class ContextBuilder:
    # Turns retrieved chunks into one numbered context string + a source map for citations
    def __init__(self, count_tokens, cfg_path="config/settings.yaml"):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f).get("context", {})
        self.count_tokens = count_tokens                           # same tokenizer as chunking
        self.max_tokens = cfg.get("max_tokens", 2500)              # budget for all chunks together
        self.min_rerank_score = cfg.get("min_rerank_score", -5.0)  # below this = not relevant enough

    def build(self, chunks: list) -> dict:
        # Chunks arrive best first (reranked); keep them in that order
        blocks, sources, dropped = [], [], []
        used = 0

        for c in chunks:
            # 1) Relevance threshold: drop chunks the reranker scored as unrelated
            score = c.get("rerank_score")
            if score is not None and score < self.min_rerank_score:
                dropped.append({"chunk_id": c["chunk_id"], "reason": f"low score {score}"})
                continue

            # 2) Token budget: stop adding once the context would get too long
            n = self.count_tokens(c["text"])
            if used + n > self.max_tokens:
                dropped.append({"chunk_id": c["chunk_id"], "reason": f"over budget ({used}+{n} > {self.max_tokens})"})
                continue
            used += n

            # 3) Number the chunk so the LLM can cite it as [1], [2], ...
            num = len(sources) + 1
            page = f", page {c['page']}" if c.get("page") is not None else ""

            # Header shows the LLM which company / doc type each chunk comes from
            meta = [f"source: {c['source']}{page}"]
            for key in ("company", "type", "year"):
                if c.get(key):
                    meta.append(f"{key}: {c[key]}")
            blocks.append(f"[{num}] ({' | '.join(meta)})\n{c['text'].strip()}")

            # 4) Source map: [n] -> where the text came from (traceability)
            sources.append({
                "n": num,
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "page": c.get("page"),
                "company": c.get("company"),
                "type": c.get("type"),
                "year": c.get("year"),
                "rerank_score": score,
                "found_by": c.get("found_by"),
                "n_tokens": n,
            })

        return {
            "context": "\n\n".join(blocks),                        # goes into the prompt
            "sources": sources,                                    # shown under the answer
            "dropped": dropped,                                    # why chunks were left out
            "total_tokens": used,
        }


if __name__ == "__main__":
    # Run from src/:  python -m pipelines.context_builder "your question"
    from retriever.hybrid_retriever import HybridRetriever

    question = " ".join(sys.argv[1:]) or "Explain how credit underwriting works"
    retriever = HybridRetriever()
    builder = ContextBuilder(retriever.embedder.count_tokens)     # reuse the loaded embedder's tokenizer

    out = builder.build(retriever.search(question))
    print(f"Query: {question}")
    print(f"Context tokens: {out['total_tokens']} / {builder.max_tokens}\n")
    print("Sources:")
    for s in out["sources"]:
        print(f"  [{s['n']}] {s['source']} page={s['page']} | {s['company']} ({s['type']}, {s['year']}) "
              f"rerank={s['rerank_score']} found_by={s['found_by']}")
    print("\nDropped:")
    for d in out["dropped"] or [{"chunk_id": "-", "reason": "nothing dropped"}]:
        print(f"  {d['chunk_id']}: {d['reason']}")
    print("\n--- Context sent to LLM ---\n" + out["context"][:1500])