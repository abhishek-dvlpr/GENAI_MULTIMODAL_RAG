import sys
import time

from generator.llm_client import LLMClient
from retriever.query_engine import QueryEngine


def build_context(results) -> str:
    # Turn retrieved chunks into one numbered text block, each labelled with its source
    # so the LLM can cite where every fact came from
    blocks = []
    for n, r in enumerate(results, start=1):                 # number chunks [1], [2], ...
        # "file, page N" for PDFs; just the file name for formats without pages
        where = f"{r['source']}, page {r['page']}" if r["page"] else r["source"]
        blocks.append(f"[{n}] ({where})\n{r['text']}")
    return "\n\n".join(blocks)                               # blank line between chunks


def answer(question: str, engine: QueryEngine, llm: LLMClient) -> dict:
    # Full RAG loop: retrieve -> augment -> generate
    results = engine.search(question)                        # 1. Retrieve: top-k most similar chunks

    with open("prompts/rag_answer.txt", encoding="utf-8") as f:
        template = f.read()                                  # prompt rules kept in a file, not in code
    # 2. Augment: fill the {context} and {question} placeholders in the template
    prompt = template.format(context=build_context(results), question=question)

    reply = llm.generate(prompt)                             # 3. Generate: send the prompt to the LLM (phi3 via Ollama)
    # Return chunk ids too, so we can later check the answer really came from them (Day 5)
    return {"answer": reply, "sources": [r["chunk_id"] for r in results]}


if __name__ == "__main__":
    # Run from src/:  python -m pipelines.rag_answer "your question"
    q = " ".join(sys.argv[1:]) or "How does credit underwriting work?"   # default question
    start_time = time.perf_counter()
    out = answer(q, QueryEngine(), LLMClient())              # load retriever + LLM client, then ask
    end_time = time.perf_counter()
    print(f"\nExecution Time: {end_time - start_time:.2f} seconds")
    print("\n" + "=" * 80 + "\n")
    print(f"\nQuestion: {q}\n")
    print(out["answer"])
    print("\nSources:")
    for n, s in enumerate(out["sources"], start=1):
        print(f"  [{n}] {s}")      # [n] wahi number jo answer mein aata hai