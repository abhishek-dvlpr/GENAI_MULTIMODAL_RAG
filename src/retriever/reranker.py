import sys

from sentence_transformers import CrossEncoder


class Reranker:
    # Cross-encoder: reads (question, chunk) together and gives a sharper relevance score
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size=16):
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name)                     # downloads once (~90 MB), then cached

    def rerank(self, query: str, candidates: list, top_k: int = None) -> list:
        # Score every candidate against the query, best first; keeps all earlier fields
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]          # one (question, chunk) pair each
        scores = self.model.predict(pairs, batch_size=self.batch_size)
        ranked = [{**c, "rerank_score": round(float(s), 4)} for c, s in zip(candidates, scores)]
        ranked.sort(key=lambda c: c["rerank_score"], reverse=True)  # higher = more relevant
        return ranked[:top_k] if top_k else ranked


if __name__ == "__main__":
    # Run from src/:  python -m retriever.reranker "your question"
    # Shows hybrid order vs reranked order for the same 20 candidates
    from retriever.hybrid_retriever import HybridRetriever

    question = " ".join(sys.argv[1:]) or "How old do I have to be to borrow money?"
    candidates = HybridRetriever().retrieve_candidates(question)[:20]
    reranked = Reranker().rerank(question, candidates, top_k=5)

    print(f"Query: {question}\n")
    print("Hybrid top 5 (before rerank):")
    for i, c in enumerate(candidates[:5], start=1):
        print(f"  {i}. {c['source']} page={c['page']} rrf={c['rrf_score']}")
    print("\nReranked top 5:")
    for i, c in enumerate(reranked, start=1):
        old = next(n for n, x in enumerate(candidates, start=1) if x["position"] == c["position"])  # rank before rerank
        print(f"  {i}. {c['source']} page={c['page']} rerank={c['rerank_score']} (was #{old})")
        print("     " + c["text"][:120].replace("\n", " ") + "...")