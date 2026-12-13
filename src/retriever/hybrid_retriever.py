import hashlib
import json
import re
import sys

import faiss
import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from embeddings.embedder import Embedder
from retriever.reranker import Reranker

def tokenize(text: str) -> list:
    # Lowercase and split into words; keeps codes like "kyc-204" together
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())

class HybridRetriever:
     # Dense (FAISS) + keyword (BM25) search, merged with Reciprocal Rank Fusion
    def __init__(self, cfg_path="config/settings.yaml"):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        r = cfg["retrieval"]
        self.top_k = r["top_k"]                                    # final results (e.g. 5)
        self.candidates = r.get("candidates", 30)                  # results taken from each search
        self.rrf_k = r.get("rrf_k", 60)                            # RRF constant
        self.fallback_min_score = r.get("fallback_min_score", 0.5) # below this, dense is "unsure"

        with open(cfg["paths"]["index_meta"]) as f:
            meta = json.load(f)
        self.embedder = Embedder(meta["model_name"])               # same model that built the index
        self.index = faiss.read_index(cfg["paths"]["index"])
        with open(cfg["paths"]["chunks"], encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]         # line i = vector i
        assert self.index.ntotal == len(self.chunks), "index and chunks.jsonl do not match"

        # BM25 built once, in the same order as chunks.jsonl, so position i = chunk i
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

        # Reranker (optional): loaded once, like the embedder
        rr = cfg.get("reranker", {})
        self.reranker = Reranker(rr["model_name"]) if rr.get("enabled") else None
        self.rerank_candidates = rr.get("candidates", 20)          # how many fused results get reranked
        self.near_dup_threshold = r.get("near_dup_threshold", 0.95) # cosine above this = near-duplicate


        # ---------- filters ----------
    def _allowed_ids(self, filters: dict):
        # Positions of chunks whose metadata matches every filter (case-insensitive); None = no filter
        if not filters:
            return None
        allowed = set()
        for i, c in enumerate(self.chunks):
            if all(str(c.get(k) or "").lower() == str(v).lower() for k, v in filters.items()):
                allowed.add(i)
        return allowed

     # ---------- the two searches ----------
    def _dense(self, query: str, allowed, n: int) -> list:
        # Returns [(position, cosine score)], best first
        q = self.embedder.embed_query(query)
        # With a filter, search everything (Flat on ~3k vectors is instant) and keep allowed ones
        k = self.index.ntotal if allowed is not None else min(n, self.index.ntotal)
        scores, ids = self.index.search(q, k)
        out = [(int(i), float(s)) for s, i in zip(scores[0], ids[0])
               if i != -1 and (allowed is None or i in allowed)]
        return out[:n]

    def _keyword(self, query: str, allowed, n: int) -> list:
        # Returns [(position, BM25 score)], best first; zero score = no shared words
        scores = self.bm25.get_scores(tokenize(query))
        if allowed is not None:
            mask = np.full(len(scores), -np.inf)
            mask[list(allowed)] = 0
            scores = scores + mask                                 # disallowed chunks drop to -inf
        order = np.argsort(scores)[::-1][:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

     # ---------- fusion ----------
    def _rrf(self, *ranked_lists) -> dict:
        # RRF: score = sum of 1 / (k + rank) over every list the chunk appears in
        fused = {}
        for name, ranked in ranked_lists:
            for rank, (pos, _) in enumerate(ranked, start=1):
                fused.setdefault(pos, {"rrf": 0.0, "found_by": []})
                fused[pos]["rrf"] += 1.0 / (self.rrf_k + rank)
                fused[pos]["found_by"].append(name)
        return fused

    def retrieve_candidates(self, query: str, filters: dict = None, n: int = None) -> list:
        # Wide first stage: dense + BM25 -> RRF (or keyword fallback) -> exact-text dedup
        n = n or self.candidates
        allowed = self._allowed_ids(filters)
        if allowed is not None and not allowed:
            return []                                              # filter matched nothing

        dense = self._dense(query, allowed, n)
        keyword = self._keyword(query, allowed, n)
        dense_score = dict(dense)
        bm25_score = dict(keyword)

        # Keyword fallback: if dense search is unsure (or empty), trust BM25's ranking
        best_dense = dense[0][1] if dense else 0.0
        if keyword and best_dense < self.fallback_min_score:
            mode = "keyword_fallback"
            fused = {pos: {"rrf": 0.0, "found_by": ["bm25"]} for pos, _ in keyword}
            order = [pos for pos, _ in keyword]
        else:
            mode = "hybrid"
            fused = self._rrf(("dense", dense), ("bm25", keyword))
            order = sorted(fused, key=lambda p: fused[p]["rrf"], reverse=True)

        results = []
        for pos in self._dedup(order):
            results.append({
                **self.chunks[pos],
                "position": pos,                                   # row in index / chunks.jsonl
                "rrf_score": round(fused[pos]["rrf"], 5),
                "dense_score": round(dense_score[pos], 4) if pos in dense_score else None,
                "bm25_score": round(bm25_score[pos], 3) if pos in bm25_score else None,
                "found_by": fused[pos]["found_by"],                # which search found it: traceability
                "mode": mode,
            })
        return results

        # ---------- deduplication ----------
    def _dedup(self, order: list) -> list:
        # Walks candidates best-first and keeps a chunk only if it is not a duplicate of one already kept
        kept, seen_ids, seen_hashes, kept_vecs = [], set(), set(), []
        removed = {"same_id": 0, "same_hash": 0, "near_dup": 0}

        for pos in order:
            chunk = self.chunks[pos]

            # 1) Same ID: the exact same chunk appearing twice
            if chunk["chunk_id"] in seen_ids:
                removed["same_id"] += 1
                continue

            # 2) Same hash: identical text (ignoring case and extra spaces) under a different ID
            text_key = hashlib.md5(" ".join(chunk["text"].lower().split()).encode()).hexdigest()
            if text_key in seen_hashes:
                removed["same_hash"] += 1
                continue

            # 3) Near duplicate: almost the same meaning (vectors are normalised, so dot product = cosine)
            vec = self.index.reconstruct(pos)                      # chunk's stored vector from FAISS
            if kept_vecs and float(np.max(np.stack(kept_vecs) @ vec)) > self.near_dup_threshold:
                removed["near_dup"] += 1
                continue

            kept.append(pos)
            seen_ids.add(chunk["chunk_id"])
            seen_hashes.add(text_key)
            kept_vecs.append(vec)

        self.last_dedup = removed                                  # how many were removed, for logging
        return kept

    def search(self, query: str, top_k: int = None, filters: dict = None, rerank: bool = True) -> list:
        # Wide candidates -> (optional) cross-encoder rerank -> final top_k
        top_k = top_k or self.top_k
        candidates = self.retrieve_candidates(query, filters)
        if rerank and self.reranker:
            return self.reranker.rerank(query, candidates[:self.rerank_candidates], top_k)
        return candidates[:top_k]

if __name__ == "__main__":
    # Run from src/:  python -m retriever.hybrid_retriever "your question"
    question = " ".join(sys.argv[1:]) or "Explain how credit underwriting works"
    filters = {"year": "2024", "type": "policy"} if not sys.argv[1:] else None   # brief's example
    r = HybridRetriever()
    print(f"Query: {question} | filters: {filters}\n")
    results = r.search(question, filters=filters)
    print(f"Dedup removed: {r.last_dedup}\n")
    for rank, c in enumerate(results, start=1):
        print(f"{rank}. {c['source']} page={c['page']} | {c['mode']} | found_by={c['found_by']} "
              f"| rerank={c.get('rerank_score')} rrf={c['rrf_score']} dense={c['dense_score']} bm25={c['bm25_score']}")
        print("   " + c["text"][:150].replace("\n", " ") + "...\n")