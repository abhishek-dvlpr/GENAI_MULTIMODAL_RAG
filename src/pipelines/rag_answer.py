import argparse

from generator.llm_client import LLMClient
from pipelines.context_builder import ContextBuilder
from retriever.hybrid_retriever import HybridRetriever

REFUSAL = "I could not find this in the documents."               # must match the prompt exactly


class RAGPipeline:
    # Day 2 flow: hybrid retrieve -> rerank -> context builder -> LLM
    def __init__(self, prompt_path="prompts/rag_answer.txt"):
        self.retriever = HybridRetriever()                         # loads embedder, FAISS, BM25, reranker once
        self.builder = ContextBuilder(self.retriever.embedder.count_tokens)
        self.llm = LLMClient()
        with open(prompt_path, encoding="utf-8") as f:
            self.template = f.read()

    def answer(self, question: str, filters: dict = None) -> dict:
        chunks = self.retriever.search(question, filters=filters)  # 1. retrieve + rerank
        ctx = self.builder.build(chunks)                           # 2. threshold + budget + numbering

        # Nothing relevant survived: refuse without calling the LLM
        if not ctx["sources"]:
            return {"answer": REFUSAL, "sources": [], "dropped": ctx["dropped"], "tokens": 0}

        prompt = self.template.format(context=ctx["context"], question=question)  # 3. augment
        reply = self.llm.generate(prompt)                          # 4. generate
        return {"answer": reply, "sources": ctx["sources"], "dropped": ctx["dropped"],
                "tokens": ctx["total_tokens"]}


if __name__ == "__main__":
    # Run from src/:
    #   python -m pipelines.rag_answer "Explain how credit underwriting works" --type policy --year 2024
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="*")
    p.add_argument("--type")
    p.add_argument("--year")
    p.add_argument("--company")
    args = p.parse_args()

    question = " ".join(args.question) or "Explain how credit underwriting works"
    filters = {k: v for k, v in {"type": args.type, "year": args.year, "company": args.company}.items() if v}

    out = RAGPipeline().answer(question, filters or None)
    print(f"Question: {question} | filters: {filters or None}\n")
    print(out["answer"])
    print(f"\nSources ({out['tokens']} context tokens):")
    for s in out["sources"]:
        page = f" page {s['page']}" if s["page"] is not None else ""
        company = f" | {s['company']}" if s.get("company") else ""
        print(f"  [{s['n']}] {s['source']}{page}{company} ({s.get('type')}, {s.get('year')}) "
              f"| rerank={s['rerank_score']} found_by={s['found_by']}")
    if out["dropped"]:
        print("Dropped:")
        for d in out["dropped"]:
            print(f"  {d['chunk_id']}: {d['reason']}")