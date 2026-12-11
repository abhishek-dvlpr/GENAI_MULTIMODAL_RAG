import json
import sys

import faiss
import yaml

from embeddings.embedder import Embedder

class QueryEngine:
    # Loads the index once, then finds the most relevant chunks for any question (no LLM here)
    def __init__(self, cfg_path="config/settings.yaml"):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.top_k = cfg["retrieval"]["top_k"]                # default number of results (e.g. 5)

        with open(cfg["paths"]["index_meta"]) as f:
            meta = json.load(f)                               # model name, dim, vector count
        # Use the same model that built the index, else query and chunk vectors won't be comparable
        self.embedder = Embedder(meta["model_name"])

        self.index = faiss.read_index(cfg["paths"]["index"])  # load index.faiss from disk into memory
        with open(cfg["paths"]["chunks"], encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]    # line i = chunk for vector i

        # Index and chunks.jsonl must come from the same ingest run
        assert self.index.ntotal == len(self.chunks), "index and chunks.jsonl do not match"

    def search(self, query: str, k: int = None):
        # Return the k chunks closest in meaning to the query, best first
        k = k or self.top_k                                   # use config value if k not given
        # k=20
        q_vec = self.embedder.embed_query(query)              # query -> vector (BGE prefix + normalised), shape (1, 384)
        scores, ids = self.index.search(q_vec, k)             # k nearest vectors: similarity scores + positions
        results = []
        for score, idx in zip(scores[0], ids[0]):             # [0] = results for our single query
            if idx == -1:                                     # FAISS pads with -1 when fewer than k vectors exist
                continue
            # Copy the chunk's text + metadata and add its cosine similarity score
            results.append({**self.chunks[idx], "score": round(float(score), 4)})
        return results

if __name__ == "__main__":
    # Run from src/:  python -m retriever.query_engine "your question here"
    # sys.argv[1:] = words typed after the command; join them back into one question
    question = " ".join(sys.argv[1:]) or "How does credit underwriting work?"   # default if none given
    engine = QueryEngine()                                     # loads model, index and chunks once
    for rank, r in enumerate(engine.search(question), start=1):   # rank 1 = best match
        print(f"{rank}. score={r['score']}  {r['source']}  page={r['page']}")   # where the chunk came from
        # First 200 characters of the chunk, newlines removed so each result fits on one line
        print("   " + r["text"][:200].replace("\n", " ") + "...\n")