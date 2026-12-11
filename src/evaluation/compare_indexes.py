import json
import math
import time

import faiss
import numpy as np
import yaml

from embeddings.embedder import Embedder


def build_flat(vecs, dim):
    # exact: har vector se compare
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)
    return index


def build_ivf(vecs, dim):
    # vectors ko nlist clusters mein baanto, phir paas ke clusters mein hi dhoondo
    nlist = max(1, int(math.sqrt(len(vecs))))
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(vecs)                                       # k-means clusters seekho
    index.add(vecs)
    index.nprobe = max(1, nlist // 10)                      # kitne clusters dekhne hain
    return index


def build_hnsw(vecs, dim, m=32):
    # graph banao: har vector apne M padosiyon se juda
    index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200                         # build ke time kitna dhyaan se
    index.add(vecs)
    index.hnsw.efSearch = 64                                # search ke time kitne candidates
    return index


def timed_search(index, queries, k):
    start = time.perf_counter()
    _, ids = index.search(queries, k)
    ms = (time.perf_counter() - start) * 1000 / len(queries)
    return ids, ms


def overlap(ids_a, ids_b):
    # Flat ke results mein se kitne is index ne bhi diye
    hits = sum(len(set(a) & set(b)) for a, b in zip(ids_a, ids_b))
    return hits / ids_a.size


def main(k=5):
    with open("config/settings.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(cfg["paths"]["index_meta"]) as f:
        meta = json.load(f)

    vecs = np.load(cfg["paths"]["embeddings"])              # Step 5 ke saved vectors
    dim = vecs.shape[1]
    embedder = Embedder(meta["model_name"])
    with open("evaluation/test_questions.json", encoding="utf-8") as f:
        questions = [t["question"] for t in json.load(f)]
    queries = np.vstack([embedder.embed_query(q) for q in questions])

    print(f"{len(vecs)} vectors, {len(queries)} queries, k={k}\n")
    print(f"{'index':<6} {'build s':>8} {'ms/query':>9} {'same as Flat':>13}")

    flat_ids = None
    for name, build in [("Flat", build_flat), ("IVF", build_ivf), ("HNSW", build_hnsw)]:
        t0 = time.perf_counter()
        index = build(vecs, dim)
        build_s = time.perf_counter() - t0
        ids, ms = timed_search(index, queries, k)
        if flat_ids is None:
            flat_ids = ids                                  # Flat = sahi jawab
        print(f"{name:<6} {build_s:>8.3f} {ms:>9.3f} {overlap(flat_ids, ids):>12.0%}")


if __name__ == "__main__":
    main()